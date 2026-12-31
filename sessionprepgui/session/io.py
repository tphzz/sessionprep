"""Session save / load for SessionPrep GUI.

Serialises the full analysis state (detector results, processor results,
user edits) to a ``.spsession`` JSON file so a session can be restored
without re-running analysis.

Format versioning
-----------------
``CURRENT_VERSION`` is bumped for incompatible schema changes.  ``_MIGRATIONS``
maps version N → a callable that upgrades a raw dict from version N to N+1.
``load_session()`` applies all necessary migrations before returning.
"""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from dataclasses import asdict
from typing import Any
from collections.abc import Callable

from sessionpreplib.audio_utils import file_revision, legacy_patterns_to_regex
from sessionpreplib.config import (
    FADER_REBALANCE_P100,
    HEADROOM_MODE_CUSTOM,
    migrate_legacy_config,
    migrate_legacy_override,
    migrate_legacy_overrides,
    resolve_session_config,
    validate_structured_config,
)
from sessionpreplib.file_io import atomic_writer
from sessionpreplib.detector import TrackDetector
from sessionpreplib.detectors import default_detectors
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    VALID_GAIN_STAGING_MODES,
    CorrectedAnalysis,
    RmsMeasurementKey,
    DetectorResult,
    IssueLocation,
    LifecyclePhase,
    ProcessorResult,
    Severity,
    TrackContext,
    TransferEntry,
)
from sessionpreplib.topology import (
    ChannelRoute,
    TopologyEntry,
    TopologyMapping,
    TopologySource,
)
from sessionpreplib.repairs import RepairRecipe
from sessionpreplib.triage import deserialize_triage_map, serialize_triage_map

# ---------------------------------------------------------------------------
# Version & migration table
# ---------------------------------------------------------------------------

CURRENT_VERSION: int = 14

LEGACY_P100_REBALANCE_BASELINE = "legacy_p100"
LEGACY_V12_REBALANCE_BASELINE = "legacy_v12"
LEGACY_V13_NO_POST_CAP_BASELINE = "legacy_v13_no_post_cap"
VALID_REBALANCE_BASELINES: frozenset[str] = frozenset({
    LEGACY_P100_REBALANCE_BASELINE,
    LEGACY_V12_REBALANCE_BASELINE,
    LEGACY_V13_NO_POST_CAP_BASELINE,
})


def _migrate_v7_processor_result(pr: dict[str, Any], orig_override: str | None) -> None:
    """Normalize legacy Transient/Sustained ProcessorResult fields to Peak-Capped RMS."""
    cls = str(pr.get("classification", ""))
    data = pr.setdefault("data", {})
    if not isinstance(data, dict):
        data = {}
        pr["data"] = data
    if cls.startswith("Transient"):
        pr["classification"] = "Peak" if orig_override == "Transient" else "Auto (Peak)"
        data.setdefault("mode", "Peak" if orig_override == "Transient" else "Auto")
        data.setdefault("governing", "Peak")
        data.setdefault("rms_anchor_active", False)
    elif cls.startswith("Sustained"):
        pr["classification"] = "Auto (RMS)"
        data.setdefault("mode", "Auto")
        data.setdefault("governing", "RMS")
        data.setdefault("rms_anchor_active", True)


def _migrate_v7_to_v8(d: dict) -> dict:
    """Migrate v7 bimodal classifier sessions to v8 Peak-Capped RMS."""
    out = deepcopy(d)
    out["version"] = 8
    out["_migrated_from_v7"] = True
    if isinstance(out.get("session_config"), dict):
        out["session_config"], _ = migrate_legacy_config(out["session_config"])
    if isinstance(out.get("session_config_overrides"), dict):
        cleaned_ov: dict[str, Any] = {}
        for path, val in out["session_config_overrides"].items():
            if not isinstance(path, str) or path.startswith("detectors.audio_classifier"):
                continue
            if path in ("processors.bimodal_normalize.force_sustained", "force_sustained"):
                continue
            if path in ("processors.bimodal_normalize.force_transient", "force_transient"):
                pattern = legacy_patterns_to_regex(val)
                if pattern:
                    cleaned_ov["processors.bimodal_normalize.force_peak"] = pattern
                continue
            cleaned_ov[path] = val
        out["session_config_overrides"] = cleaned_ov
    has_auto_gain_shift = False
    for bucket in ("tracks", "output_tracks"):
        tracks = out.get(bucket)
        if not isinstance(tracks, dict):
            continue
        for tdata in tracks.values():
            if not isinstance(tdata, dict):
                continue
            orig_override = tdata.get("classification_override")
            skipped = "bimodal_normalize" in (tdata.get("processor_skip") or ())
            pr = (tdata.get("processor_results") or {}).get("bimodal_normalize")
            if isinstance(pr, dict):
                if bucket == "tracks" and not skipped and orig_override is None and str(pr.get("classification", "")).startswith("Transient"):
                    has_auto_gain_shift = True
                _migrate_v7_processor_result(pr, orig_override)
            tdata["classification_override"] = migrate_legacy_override(orig_override)
            det_res = tdata.get("detector_results")
            if isinstance(det_res, dict):
                det_res.pop("audio_classifier", None)
            ca = tdata.get("corrected_analysis")
            if isinstance(ca, dict):
                for sub in ("results", "support_results"):
                    if isinstance(ca.get(sub), dict):
                        ca[sub].pop("audio_classifier", None)
    if out.get("prepare_state") == "ready" and has_auto_gain_shift:
        out["prepare_state"] = "stale"
    return out


def _migrate_v11_to_v12(d: dict) -> dict:
    """Preserve exact P100 unrelaxed recall on pre-v12 sessions across GUI and BatchManager."""
    out = deepcopy(d)
    out["version"] = 12
    cfg = out.get("session_config")
    analysis = cfg.get("analysis") if isinstance(cfg, dict) else None
    has_explicit_mode = isinstance(analysis, dict) and ("fader_rebalance_mode" in analysis)
    if not has_explicit_mode:
        if isinstance(analysis, dict):
            analysis.setdefault("fader_rebalance_mode", FADER_REBALANCE_P100)
            analysis.setdefault("fader_outlier_headroom_db", 2.0)
            analysis.setdefault("fader_rebalance_outlier_relax", False)
        out["rebalance_baseline"] = LEGACY_P100_REBALANCE_BASELINE
    return out


def _migrate_v12_to_v13(d: dict) -> dict:
    """Preserve exact legacy_p100 / legacy_v12 solver recall on v1-v12 sessions without dirtying Config."""
    out = deepcopy(d)
    out["version"] = 13
    cfg = out.get("session_config")
    analysis = cfg.get("analysis") if isinstance(cfg, dict) else None
    existing_token = out.get("rebalance_baseline")
    if existing_token == LEGACY_P100_REBALANCE_BASELINE:
        if isinstance(analysis, dict):
            analysis.setdefault("fader_headroom_mode", HEADROOM_MODE_CUSTOM)
            analysis.setdefault("fader_strict_bus_relaxation", False)
    else:
        has_explicit_hm = isinstance(analysis, dict) and ("fader_headroom_mode" in analysis)
        if not has_explicit_hm:
            if isinstance(analysis, dict):
                analysis.setdefault("fader_headroom_mode", HEADROOM_MODE_CUSTOM)
                analysis.setdefault("fader_strict_bus_relaxation", False)
            out["rebalance_baseline"] = LEGACY_V12_REBALANCE_BASELINE
    return out


def _migrate_v13_to_v14(d: dict) -> dict:
    """Preserve exact v1-v13 fader recall (no post-fader headroom shift) without dirtying Config."""
    out = deepcopy(d)
    out["version"] = 14
    cfg = out.get("session_config")
    analysis = cfg.get("analysis") if isinstance(cfg, dict) else None
    existing_token = out.get("rebalance_baseline")
    if existing_token in (LEGACY_P100_REBALANCE_BASELINE, LEGACY_V12_REBALANCE_BASELINE):
        if isinstance(analysis, dict):
            analysis.setdefault("fader_post_headroom_enabled", False)
            analysis.setdefault("fader_post_max_peak_db", -1.0)
    else:
        has_explicit = isinstance(analysis, dict) and ("fader_post_headroom_enabled" in analysis)
        if not has_explicit:
            if isinstance(analysis, dict):
                analysis.setdefault("fader_post_headroom_enabled", False)
                analysis.setdefault("fader_post_max_peak_db", -1.0)
            out["rebalance_baseline"] = LEGACY_V13_NO_POST_CAP_BASELINE
    return out


# Each entry upgrades from key-version to key+1.
_MIGRATIONS: dict[int, Callable[[dict], dict]] = {
    1: lambda d: {
        **d,
        "topology": None,
        "transfer_manifest": [],
        "version": 2,
    },
    2: lambda d: {
        **d,
        "topology_applied": False,
        "version": 3,
    },
    3: lambda d: {
        **d,
        "recursive_scan": False,
        "version": 4,
    },
    4: lambda d: {
        **d,
        "project_name": "",
        "version": 5,
    },
    5: lambda d: {
        **d,
        "output_tracks": {},
        "version": 6,
    },
    6: lambda d: {**d, "version": 7},
    7: _migrate_v7_to_v8,
    8: lambda d: {
        **d,
        "preserve_incoming_balance": True,
        "version": 9,
    },
    9: lambda d: {
        **d,
        "gain_staging_mode": (
            GAIN_STAGING_PRESERVE_MIX if bool(d.get("preserve_incoming_balance", True)) else GAIN_STAGING_UNITY
        ),
        "version": 10,
    },
    10: lambda d: {
        **d,
        "detection_triage": [],
        "version": 11,
    },
    11: _migrate_v11_to_v12,
    12: _migrate_v12_to_v13,
    13: _migrate_v13_to_v14,
}


def _migrate(data: dict) -> dict:
    """Upgrade *data* in-place from its stored version to CURRENT_VERSION."""
    if not isinstance(data, dict):
        raise ValueError("Expected a session object.")
    v = data.get("version", 1)
    if type(v) is not int:
        raise ValueError("Session version must be an integer.")
    if v > CURRENT_VERSION:
        raise ValueError(
            f"Session file was saved with a newer version of SessionPrep "
            f"(file version {v}, this build supports up to {CURRENT_VERSION}). "
            f"Please upgrade SessionPrep."
        )
    while v < CURRENT_VERSION:
        fn = _MIGRATIONS.get(v)
        if fn is None:
            raise ValueError(
                f"No migration path from version {v} to {v + 1}."
            )
        data = fn(data)
        v += 1
    return data


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _ser_issue(issue: IssueLocation) -> dict:
    return {
        "sample_start": issue.sample_start,
        "sample_end": issue.sample_end,
        "channel": issue.channel,
        "severity": issue.severity.value,
        "label": issue.label,
        "description": issue.description,
        "freq_min_hz": issue.freq_min_hz,
        "freq_max_hz": issue.freq_max_hz,
    }


def _deser_issue(d: dict) -> IssueLocation:
    return IssueLocation(
        sample_start=d["sample_start"],
        sample_end=d.get("sample_end"),
        channel=d.get("channel"),
        severity=Severity(d["severity"]),
        label=d.get("label", ""),
        description=d.get("description", ""),
        freq_min_hz=d.get("freq_min_hz"),
        freq_max_hz=d.get("freq_max_hz"),
    )


def _ser_detector_result(r: DetectorResult) -> dict:
    nonfinite: list[str] = []
    result = {
        "detector_id": r.detector_id,
        "severity": r.severity.value,
        "summary": r.summary,
        "detail_lines": r.detail_lines,
        "hint": r.hint,
        "error": r.error,
        "data": _make_json_safe(r.data, nonfinite),
        "issues": [_ser_issue(i) for i in r.issues],
    }
    if nonfinite:
        result["nonfinite"] = nonfinite
    if not r.applicable:
        result["applicable"] = False
    return result


def _deser_detector_result(d: dict) -> DetectorResult:
    data = deepcopy(d.get("data", {}))
    for path, value in d.get("nonfinite", []):
        parent = data
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = float(value)
    if d["detector_id"] == "subsonic" and "per_channel" in data:
        data["per_channel"] = {int(ch): reading for ch, reading in data["per_channel"].items()}
    return DetectorResult(
        detector_id=d["detector_id"],
        severity=Severity(d["severity"]),
        summary=d.get("summary", ""),
        data=data,
        detail_lines=d.get("detail_lines", []),
        hint=d.get("hint"),
        error=d.get("error"),
        issues=[_deser_issue(i) for i in d.get("issues", [])],
        applicable=d.get("applicable", True),
    )


def _read_verified_results(records: dict, track: TrackContext) -> dict[str, DetectorResult]:
    results = {}
    for key, entry in records.items():
        if (entry["detector_id"] != key or not isinstance(entry.get("data"), dict)
                or not isinstance(entry.get("applicable", True), bool)):
            raise ValueError("Invalid saved detector evidence")
        result = _deser_detector_result(entry)
        for issue in result.issues:
            start = issue.sample_start
            end = start if issue.sample_end is None else issue.sample_end
            channel = issue.channel
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start <= end < track.total_samples
                    or (channel is not None and (type(channel) is not int or not 0 <= channel < track.channels))):
                raise ValueError("Invalid saved detector location")
            low, high = issue.freq_min_hz, issue.freq_max_hz
            for bound in (low, high):
                if bound is not None and (type(bound) not in (float, int) or not math.isfinite(bound) or bound < 0):
                    raise ValueError("Invalid saved detector frequency")
            if low is not None and high is not None and high < low:
                raise ValueError("Invalid saved detector frequency range")
        results[key] = result
    return results


def _ser_processor_result(r: ProcessorResult) -> dict:
    nonfinite: list = []
    gain_val = r.gain_db if isinstance(r.gain_db, (int, float)) and math.isfinite(float(r.gain_db)) else None
    result = {
        "processor_id": r.processor_id,
        "gain_db": gain_val,
        "classification": r.classification,
        "method": r.method,
        "data": _make_json_safe(r.data, nonfinite),
        "error": r.error,
    }
    if gain_val is None and isinstance(r.gain_db, (int, float)):
        result["gain_db_nonfinite"] = str(r.gain_db)
    if nonfinite:
        result["nonfinite"] = nonfinite
    if r.measurement_key is not None:
        result["measurement_key"] = asdict(r.measurement_key)
    return result


_LEGACY_MEASURED_KEYS = (
    "_measured_window_ms",
    "_measured_stereo_mode",
    "_measured_gate_relative_db",
    "_measured_anchor_spec",
)


def _validate_measurement_key_fields(
    window_ms: Any, stereo_mode: Any, gate_relative_db: Any, anchor_spec: Any,
) -> RmsMeasurementKey:
    if (
        type(window_ms) is not int
        or not isinstance(stereo_mode, str)
        or type(gate_relative_db) not in (int, float)
        or not math.isfinite(float(gate_relative_db))
        or not isinstance(anchor_spec, str)
    ):
        raise ValueError("Invalid measurement_key in processor result.")
    return RmsMeasurementKey(
        window_ms=window_ms,
        stereo_mode=stereo_mode,
        gate_relative_db=float(gate_relative_db),
        anchor_spec=anchor_spec,
    )


def _deser_processor_result(d: dict) -> ProcessorResult:
    data = deepcopy(d.get("data", {}))
    for path, value in d.get("nonfinite", []):
        parent: Any = data
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = float(value)
    if "gain_db_nonfinite" in d:
        gain_db = float(d["gain_db_nonfinite"])
    else:
        raw_g = d.get("gain_db", 0.0)
        gain_db = float(raw_g) if raw_g is not None else 0.0
    mkey: RmsMeasurementKey | None = None
    raw_mkey = d.get("measurement_key")
    if raw_mkey is not None:
        if not isinstance(raw_mkey, dict) or not {"window_ms", "stereo_mode", "gate_relative_db", "anchor_spec"} <= raw_mkey.keys():
            raise ValueError("Invalid measurement_key in processor result.")
        mkey = _validate_measurement_key_fields(
            raw_mkey["window_ms"],
            raw_mkey["stereo_mode"],
            raw_mkey["gate_relative_db"],
            raw_mkey["anchor_spec"],
        )
    elif all(k in data for k in _LEGACY_MEASURED_KEYS):
        mkey = _validate_measurement_key_fields(
            data["_measured_window_ms"],
            data["_measured_stereo_mode"],
            data["_measured_gate_relative_db"],
            data["_measured_anchor_spec"],
        )
    for k in _LEGACY_MEASURED_KEYS:
        data.pop(k, None)
    return ProcessorResult(
        processor_id=d["processor_id"],
        gain_db=gain_db,
        classification=d.get("classification", ""),
        method=d.get("method", ""),
        data=data,
        error=d.get("error"),
        measurement_key=mkey,
    )


def _make_json_safe(obj: Any, nonfinite: list | None = None, path: tuple = ()) -> Any:
    """Recursively convert non-JSON-serialisable values to safe equivalents."""
    if isinstance(obj, dict):
        if nonfinite is None:
            return {k: _make_json_safe(v) for k, v in obj.items()}
        return {str(k): _make_json_safe(v, nonfinite, (*path, str(k))) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if nonfinite is None:
            return [_make_json_safe(v) for v in obj]
        return [_make_json_safe(v, nonfinite, (*path, i)) for i, v in enumerate(obj)]
    if isinstance(obj, float):
        # Handle inf / nan
        if not math.isfinite(obj):
            if nonfinite is not None:
                nonfinite.append([list(path), str(obj)])
            return None
        return obj
    if hasattr(obj, "value"):  # Enum
        return obj.value
    if isinstance(obj, (int, str, bool, type(None))):
        return obj
    return str(obj)


def _serialize_track(track: TrackContext) -> dict:
    data = {
        "status": track.status,
        "channels": track.channels,
        "samplerate": track.samplerate,
        "total_samples": track.total_samples,
        "bitdepth": track.bitdepth,
        "subtype": track.subtype,
        "duration_sec": track.duration_sec,
        "group": track.group,
        "classification_override": track.classification_override,
        "rms_anchor_override": track.rms_anchor_override,
        "processor_skip": sorted(track.processor_skip),
        "detector_results": {
            k: _ser_detector_result(v)
            for k, v in track.detector_results.items()
        },
        "processor_results": {
            k: _ser_processor_result(v)
            for k, v in track.processor_results.items()
        },
    }
    if track.repair_overrides:
        data["repair_overrides"] = dict(track.repair_overrides)
    if track.repair_recipe.active:
        data["repair_recipe"] = asdict(track.repair_recipe)
    matches_file = track.source_sample_digest is not None and track.detector_sample_digest == track.source_sample_digest
    if matches_file and track.detector_analysis_key is not None:
        data["detector_analysis_key"] = track.detector_analysis_key
    if matches_file:
        data["detector_sample_digest"] = track.detector_sample_digest
    if track.source_file_revision is not None:
        data["source_file_revision"] = track.source_file_revision
    if matches_file and track.corrected_analysis is not None and track.repair_recipe.active:
        corrected_payload: dict[str, Any] = {
            "key": track.corrected_analysis.key,
            "results": {k: _ser_detector_result(v) for k, v in track.corrected_analysis.results.items()},
        }
        if track.corrected_analysis.support_results:
            corrected_payload["support_results"] = {
                k: _ser_detector_result(v) for k, v in track.corrected_analysis.support_results.items()}
        data["corrected_analysis"] = corrected_payload
    if track.repair_measurements:
        data["repair_measurements"] = _make_json_safe(track.repair_measurements)
    if "repair_error" in track._cache:
        data["repair_error"] = track._cache["repair_error"]
    if track.manual_gain_db is not None:
        data["manual_gain_db"] = track.manual_gain_db
    if track.rebalance_outlier_override is not None:
        data["rebalance_outlier_override"] = bool(track.rebalance_outlier_override)
    if track.applied_processors:
        data["applied_processors"] = list(track.applied_processors)
    if track.source_file_signature is not None:
        data["source_file_signature"] = list(track.source_file_signature)
    return data


def _deserialize_track(filename: str, filepath: str, d: dict, *, output: bool = False) -> TrackContext:
    status = d.get("status", "OK") if output or os.path.isfile(filepath) else "Error"
    track = TrackContext(
        filename=filename,
        filepath=filepath,
        audio_data=None,
        samplerate=d.get("samplerate", 0),
        channels=d.get("channels", 0),
        total_samples=d.get("total_samples", 0),
        bitdepth=d.get("bitdepth", ""),
        subtype=d.get("subtype", ""),
        duration_sec=d.get("duration_sec", 0.0),
        status=status,
    )
    track.group = d.get("group")
    track.classification_override = d.get("classification_override")
    track.rms_anchor_override = d.get("rms_anchor_override")
    track.processor_skip = set(d.get("processor_skip", []))
    track.repair_overrides = dict(d.get("repair_overrides", {}))
    track.repair_recipe = RepairRecipe(**d.get("repair_recipe", {}))
    track.detector_analysis_key = d.get("detector_analysis_key")
    track.detector_sample_digest = d.get("detector_sample_digest")
    track.source_sample_digest = track.detector_sample_digest
    track.source_file_revision = d.get("source_file_revision")
    track.repair_measurements = d.get("repair_measurements", {})
    if d.get("repair_error"):
        track._cache["repair_error"] = d["repair_error"]
    track.manual_gain_db = d.get("manual_gain_db")
    raw_out_ov = d.get("rebalance_outlier_override")
    if raw_out_ov is not None and not isinstance(raw_out_ov, bool):
        raise ValueError(f"Invalid 'rebalance_outlier_override' on track '{filename}': expected boolean or null.")
    track.rebalance_outlier_override = raw_out_ov
    track.applied_processors = list(d.get("applied_processors", []))
    if d.get("source_file_signature") is not None:
        track.source_file_signature = tuple(d["source_file_signature"])
    track.detector_results = {
        k: _deser_detector_result(v)
        for k, v in d.get("detector_results", {}).items()
    }
    verified = d.get("corrected_analysis")
    if verified and track.repair_recipe.active and track.status == "OK":
        try:
            stat = os.stat(filepath)
            if ((stat.st_size, stat.st_mtime_ns) == track.source_file_signature
                    and track.source_file_revision is not None
                    and isinstance(verified, dict) and isinstance(verified.get("key"), str)
                    and isinstance(verified.get("results"), dict)
                    and isinstance(verified.get("support_results", {}), dict)):
                snapshot = CorrectedAnalysis(
                    verified["key"], _read_verified_results(verified["results"], track),
                    _read_verified_results(verified.get("support_results", {}), track))
                revision = file_revision(filepath, stat, allow_digest=False)
                if revision == track.source_file_revision:
                    track.corrected_analysis = snapshot
                elif revision is None:
                    # Network volumes without a change stamp require a file
                    # digest. The background planner validates it before reuse.
                    track._cache["unvalidated_corrected_analysis"] = snapshot
        except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError):
            # An unavailable source or unreadable optional comparison needs a fresh check.
            track.corrected_analysis = None
    track.processor_results = {
        k: _deser_processor_result(v)
        for k, v in d.get("processor_results", {}).items()
    }
    if output:
        track.processed_filepath = d.get("processed_filepath")
        track.prepared_file_revision = d.get("prepared_file_revision")
        track.prepared_fader_db = d.get("prepared_fader_db")
        signature = d.get("prepared_file_signature")
        if signature is not None:
            track.prepared_file_signature = tuple(signature)
    return track


def _serialize_output_track(track: TrackContext) -> dict:
    d = _serialize_track(track)
    d["filepath"] = track.filepath
    d["processed_filepath"] = track.processed_filepath
    if track.prepared_file_revision is not None:
        d["prepared_file_revision"] = track.prepared_file_revision
    if track.prepared_fader_db is not None:
        d["prepared_fader_db"] = track.prepared_fader_db
    if track.prepared_file_signature is not None:
        d["prepared_file_signature"] = list(track.prepared_file_signature)
    return d


_LAYOUT_SIGNAL_IDS = frozenset(
    d.id for d in default_detectors() if isinstance(d, TrackDetector) and d.phase == LifecyclePhase.PHASE1
)


def capture_phase1_sources(tracks: list[TrackContext]) -> dict:
    """Save measurements of the inputs independently of any edits to the layout."""
    records = {}
    for track in tracks:
        if track.status != "OK" or not track.source_file_revision or not track.layout_analysis_key:
            continue
        results = {key: _ser_detector_result(result) for key, result in track.detector_results.items()
                   if key in _LAYOUT_SIGNAL_IDS}
        if results:
            records[track.filename] = {
                "revision": track.source_file_revision,
                "signature": track.source_file_signature,
                "settings": track.layout_analysis_key,
                "results": results,
            }
    return records


def restore_phase1_source(track: TrackContext, record: dict | None, verification) -> bool:
    """Reuse a complete input measurement only when the original file still matches."""
    try:
        if (not isinstance(record, dict) or record["settings"] != verification.layout_settings_key
                or record["results"].keys() != verification.layout_ids
                or tuple(record["signature"]) != track.source_file_signature):
            return False
        stat = os.stat(track.filepath)
        revision = file_revision(track.filepath, stat, allow_digest=False)
        if (not revision or revision != record["revision"]
                or (stat.st_size, stat.st_mtime_ns) != track.source_file_signature):
            return False
        results = _read_verified_results(record["results"], track)
    except (OSError, TypeError, KeyError, ValueError, IndexError, AttributeError):
        return False
    track.detector_results.update(results)
    track.layout_analysis_key = verification.layout_settings_key
    track.source_file_revision = revision
    return True


def restore_layout_sources(data: dict, default_folder: str) -> str | None:
    """Rebind Phase 2 tracks to their routed sources, including legacy sessions."""
    if not data.get("topology_applied"):
        return None
    layout_dir = data.get("topology_dir") or os.path.join(data["source_dir"], default_folder)
    for track in data.get("tracks", []):
        track.filepath = os.path.join(layout_dir, track.filename)
        if not os.path.isfile(track.filepath):
            track.status = "Error"
        elif track.status == "Error":
            track.status = "OK"
    return layout_dir


# ---------------------------------------------------------------------------
# Topology serialisation helpers
# ---------------------------------------------------------------------------

def _ser_channel_route(r: ChannelRoute) -> dict:
    return {
        "source_channel": r.source_channel,
        "target_channel": r.target_channel,
        "gain": r.gain,
    }


def _deser_channel_route(d: dict) -> ChannelRoute:
    return ChannelRoute(
        source_channel=d["source_channel"],
        target_channel=d["target_channel"],
        gain=d.get("gain", 1.0),
    )


def _ser_topology_source(s: TopologySource) -> dict:
    return {
        "input_filename": s.input_filename,
        "routes": [_ser_channel_route(r) for r in s.routes],
    }


def _deser_topology_source(d: dict) -> TopologySource:
    return TopologySource(
        input_filename=d["input_filename"],
        routes=[_deser_channel_route(r) for r in d.get("routes", [])],
    )


def _ser_topology_entry(e: TopologyEntry) -> dict:
    return {
        "output_filename": e.output_filename,
        "output_channels": e.output_channels,
        "sources": [_ser_topology_source(s) for s in e.sources],
    }


def _deser_topology_entry(d: dict) -> TopologyEntry:
    return TopologyEntry(
        output_filename=d["output_filename"],
        output_channels=d.get("output_channels", 1),
        sources=[_deser_topology_source(s) for s in d.get("sources", [])],
    )


def _ser_topology(mapping: TopologyMapping | None) -> dict | None:
    if mapping is None:
        return None
    return {
        "entries": [_ser_topology_entry(e) for e in mapping.entries],
    }


def _deser_topology(d: dict | None) -> TopologyMapping | None:
    if d is None:
        return None
    return TopologyMapping(
        entries=[_deser_topology_entry(e) for e in d.get("entries", [])],
    )


# ---------------------------------------------------------------------------
# Transfer manifest serialisation helpers
# ---------------------------------------------------------------------------

def _ser_transfer_entry(e: TransferEntry) -> dict:
    return {
        "entry_id": e.entry_id,
        "output_filename": e.output_filename,
        "daw_track_name": e.daw_track_name,
        "group": e.group,
    }


def _deser_transfer_entry(d: dict) -> TransferEntry:
    return TransferEntry(
        entry_id=d["entry_id"],
        output_filename=d["output_filename"],
        daw_track_name=d.get("daw_track_name", d["output_filename"]),
        group=d.get("group"),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def serialize_session_state(data: dict) -> dict:
    """Serialise a raw session state dict to a JSON-safe dict."""
    gs_mode = data.get("gain_staging_mode")
    if gs_mode not in VALID_GAIN_STAGING_MODES:
        gs_mode = (
            GAIN_STAGING_PRESERVE_MIX
            if bool(data.get("preserve_incoming_balance", True))
            else GAIN_STAGING_UNITY
        )
    payload = {
        "version": CURRENT_VERSION,
        "source_dir": data.get("source_dir", ""),
        "active_config_preset": data.get("active_config_preset", "Default"),
        "session_config": data.get("session_config"),
        "session_config_overrides": data.get("session_config_overrides"),
        "session_groups": data.get("session_groups", []),
        "daw_state": _make_json_safe(data.get("daw_state", {})),
        "tracks": {
            track.filename: _serialize_track(track)
            for track in data.get("tracks", [])
        },
        "phase1_sources": data.get("phase1_sources", {}),
        "output_tracks": {
            track.filename: _serialize_output_track(track)
            for track in data.get("output_tracks", [])
        },
        "topology": _ser_topology(data.get("topology")),
        "transfer_manifest": [
            _ser_transfer_entry(e)
            for e in data.get("transfer_manifest", [])
        ],
        "topology_applied": data.get("topology_applied", False),
        "topology_dir": data.get("topology_dir"),
        "prepare_state": data.get("prepare_state", "none"),
        "prepare_errors": data.get("prepare_errors", []),
        "output_gain_adjustments": data.get("output_gain_adjustments", {}),
        "base_transfer_manifest": [
            _ser_transfer_entry(e)
            for e in data.get("base_transfer_manifest", [])
        ],
        "recursive_scan": data.get("recursive_scan", False),
        "preserve_incoming_balance": gs_mode == GAIN_STAGING_PRESERVE_MIX,
        "gain_staging_mode": gs_mode,
        "project_name": data.get("project_name", ""),
        "active_daw_processor_id": data.get("active_daw_processor_id"),
        "detection_triage": serialize_triage_map(data.get("detection_triage")),
    }
    if "use_processed" in data and data["use_processed"] is not None:
        payload["use_processed"] = bool(data["use_processed"])
    if data.get("rebalance_baseline") in VALID_REBALANCE_BASELINES:
        payload["rebalance_baseline"] = data["rebalance_baseline"]
    for opt_key in ("strict_phase_groups", "dry_null_config", "stem_print_taps"):
        if data.get(opt_key):
            payload[opt_key] = _make_json_safe(data[opt_key])
    return payload

def _validate_daw_state(states: dict) -> None:
    """Check the folder data consumed by the bundled adapters and their tree."""
    for processor_id, state in states.items():
        base, _, index = processor_id.partition("_")
        if base not in ("dawproject", "protools", "reaper", "logic", "studiopro", "cubase", "ardour") or (
            index
            and not index.isdecimal()
            and not (base in ("reaper", "logic", "studiopro", "cubase", "ardour") and index == "blank")
        ):
            continue
        if not isinstance(state, dict):
            raise ValueError(f"Expected an object for DAW state '{processor_id}'.")
        folders = state.get("folders", [])
        if not isinstance(folders, list):
            raise ValueError(f"Invalid folders for '{processor_id}'.")
        folder_ids = set()
        for folder in folders:
            if (not isinstance(folder, dict) or not isinstance(folder.get("id"), str)
                    or not isinstance(folder.get("name"), str) or folder["id"] in folder_ids
                    or type(folder.get("index", 0)) is not int
                    or not isinstance(folder.get("folder_type", "basic"), str)
                    or not isinstance(folder.get("parent_id"), (str, type(None)))):
                raise ValueError(f"Invalid or duplicate folder in '{processor_id}'.")
            folder_ids.add(folder["id"])
        assignments = state.get("assignments", {})
        if not isinstance(assignments, dict) or any(not isinstance(v, str) for v in assignments.values()):
            raise ValueError(f"Invalid folder assignments for '{processor_id}'.")
        order = state.get("track_order", {})
        if not isinstance(order, dict) or any(
                not isinstance(tracks, list) or any(not isinstance(name, str) for name in tracks)
                for tracks in order.values()):
            raise ValueError(f"Invalid track order for '{processor_id}'.")
        if "bus_fader_overrides" in state:
            overrides = state["bus_fader_overrides"]
            if not isinstance(overrides, dict) or any(
                not isinstance(k, str)
                or isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for k, v in overrides.items()
            ):
                raise ValueError(f"Invalid bus fader overrides for '{processor_id}'.")
        if "bus_outlier_overrides" in state:
            bov = state["bus_outlier_overrides"]
            if not isinstance(bov, dict) or any(
                not isinstance(k, str) or not isinstance(v, bool)
                for k, v in bov.items()
            ):
                raise ValueError(f"Invalid bus outlier overrides for '{processor_id}'.")
        if "signal_flow" in state and state["signal_flow"] is not None and not isinstance(state["signal_flow"], dict):
            raise ValueError(f"Invalid signal flow cache for '{processor_id}'.")
        if "strip_overrides" in state:
            so = state["strip_overrides"]
            if not isinstance(so, dict) or any(
                not isinstance(k, str) or not isinstance(v, dict)
                for k, v in so.items()
            ):
                raise ValueError(f"Invalid strip silence overrides for '{processor_id}'.")


def _validate_editable_fields(raw: dict) -> None:
    for group in raw.get("session_groups", []):
        if not isinstance(group, dict):
            raise ValueError("Each session group must be an object.")
        for key in ("name", "color", "daw_target", "match_method", "match_pattern"):
            if key in group and not isinstance(group[key], str):
                raise ValueError(f"Invalid session group '{key}': expected text.")
        if "gain_linked" in group and not isinstance(group["gain_linked"], bool):
            raise ValueError("Invalid session group 'gain_linked': expected a boolean.")
        if "strip_silence" in group and not isinstance(group["strip_silence"], bool):
            raise ValueError("Invalid session group 'strip_silence': expected a boolean.")
    for pair in raw.get("prepare_errors", []):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise ValueError("Each Prepare error must contain a filename and message.")
    for name, advice in raw.get("output_gain_adjustments", {}).items():
        if not isinstance(advice, dict) or not {"peak_db", "reduction_db"} <= advice.keys():
            raise ValueError(f"Incomplete output gain adjustment for '{name}'.")
        for key in ("peak_db", "reduction_db", "gain_db", "target_gain_db"):
            if key in advice and (type(advice[key]) not in (float, int) or not math.isfinite(advice[key])):
                raise ValueError(f"Invalid '{key}' in output gain adjustment for '{name}'.")
    _validate_daw_state(raw.get("daw_state", {}))


def _validate_phase3_verification_fields(raw: dict) -> None:
    if raw.get("strict_phase_groups") is not None:
        if not isinstance(raw["strict_phase_groups"], list):
            raise ValueError("Invalid session field 'strict_phase_groups': expected list.")
        for idx, grp in enumerate(raw["strict_phase_groups"]):
            if not isinstance(grp, dict):
                raise ValueError(f"Invalid strict_phase_groups[{idx}]: expected object.")
            if not isinstance(grp.get("group_id"), str) or not grp["group_id"].strip():
                raise ValueError(f"Invalid strict_phase_groups[{idx}].group_id: expected non-empty text.")
            mems = grp.get("members")
            if not isinstance(mems, list) or not all(isinstance(m, str) and m.strip() for m in mems):
                raise ValueError(f"Invalid strict_phase_groups[{idx}].members: expected list of track names.")
            tap = grp.get("comparison_tap")
            if tap is not None and not isinstance(tap, str):
                raise ValueError(f"Invalid strict_phase_groups[{idx}].comparison_tap: expected text.")
            lim = grp.get("limits")
            if lim is not None:
                if not isinstance(lim, dict):
                    raise ValueError(f"Invalid strict_phase_groups[{idx}].limits: expected object.")
                for lk in ("max_residual_peak_db", "max_residual_rms_db", "max_relative_energy_db"):
                    if lk in lim and lim[lk] is not None and (type(lim[lk]) not in (int, float) or not math.isfinite(lim[lk])):
                        raise ValueError(f"Invalid strict_phase_groups[{idx}].limits.{lk}: expected finite number.")
    if raw.get("dry_null_config") is not None:
        dnc = raw["dry_null_config"]
        if not isinstance(dnc, dict):
            raise ValueError("Invalid session field 'dry_null_config': expected object.")
        for lk in ("max_residual_peak_db", "max_residual_rms_db", "max_relative_energy_db"):
            if lk in dnc and dnc[lk] is not None and (type(dnc[lk]) not in (int, float) or not math.isfinite(dnc[lk])):
                raise ValueError(f"Invalid dry_null_config.{lk}: expected finite number.")
    if raw.get("stem_print_taps") is not None:
        if not isinstance(raw["stem_print_taps"], list):
            raise ValueError("Invalid session field 'stem_print_taps': expected list.")
        for idx, tap in enumerate(raw["stem_print_taps"]):
            if not isinstance(tap, dict):
                raise ValueError(f"Invalid stem_print_taps[{idx}]: expected object.")
            if not isinstance(tap.get("node_name"), str) or not tap["node_name"].strip():
                raise ValueError(f"Invalid stem_print_taps[{idx}].node_name: expected non-empty text.")
            tp = tap.get("tap_point", "post_fader")
            if tp not in ("pre_fader", "post_fader"):
                raise ValueError(f"Invalid stem_print_taps[{idx}].tap_point: expected 'pre_fader' or 'post_fader'.")
            pl = tap.get("peak_limit_db", -1.0)
            if type(pl) not in (int, float) or not math.isfinite(pl):
                raise ValueError(f"Invalid stem_print_taps[{idx}].peak_limit_db: expected finite number.")
            if "true_peak_limit_dbtp" in tap and tap["true_peak_limit_dbtp"] is not None:
                tpl = tap["true_peak_limit_dbtp"]
                if type(tpl) not in (int, float) or not math.isfinite(tpl):
                    raise ValueError(f"Invalid stem_print_taps[{idx}].true_peak_limit_dbtp: expected finite number or null.")


def _validate_session_top_fields(raw: dict) -> None:
    for key, kind in (
        ("source_dir", str), ("project_name", str), ("active_config_preset", str),
        ("use_processed", bool), ("topology_applied", bool), ("recursive_scan", bool),
        ("preserve_incoming_balance", bool), ("gain_staging_mode", str),
        ("session_groups", list), ("tracks", dict), ("output_tracks", dict), ("daw_state", dict),
        ("prepare_errors", list), ("output_gain_adjustments", dict), ("prepare_state", str),
        ("detection_triage", list),
    ):
        if key in raw and not isinstance(raw[key], kind):
            raise ValueError(f"Invalid session field '{key}': expected {kind.__name__}.")
    for key in ("topology_dir", "active_daw_processor_id", "rebalance_baseline"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            raise ValueError(f"Invalid session field '{key}': expected text.")
    if raw.get("rebalance_baseline") is not None and raw["rebalance_baseline"] not in VALID_REBALANCE_BASELINES:
        raise ValueError(f"Invalid session field 'rebalance_baseline': {raw['rebalance_baseline']!r}.")
    _validate_phase3_verification_fields(raw)
    _validate_editable_fields(raw)
    snapshot = raw.get("session_config")
    overrides = raw.get("session_config_overrides")
    for config in (snapshot, overrides):
        if config is not None and not isinstance(config, dict):
            raise ValueError("Session configuration must be an object.")
    for config in (snapshot, resolve_session_config({}, overrides or {})):
        if config:
            for section in ("analysis", "presentation", "detectors", "processors", "daw_processors"):
                values = config.get(section, {})
                if not isinstance(values, dict):
                    raise ValueError(f"Invalid session configuration: '{section}' must be an object.")
                if section in ("detectors", "processors", "daw_processors") and any(
                        not isinstance(component, dict) for component in values.values()):
                    raise ValueError(f"Invalid session configuration: '{section}' contains an invalid component.")
            errors = validate_structured_config(config)
            if errors:
                raise ValueError(f"Invalid session configuration: {errors[0].key}: {errors[0].message}")


def deserialize_session_state(raw: dict) -> dict:
    """Deserialize a JSON-safe dict back into a session state dict."""
    raw = _migrate(raw)
    if isinstance(raw.get("session_config"), dict) or isinstance(raw.get("session_config_overrides"), dict):
        raw = dict(raw)
        if isinstance(raw.get("session_config"), dict):
            raw["session_config"], _ = migrate_legacy_config(raw["session_config"])
        if isinstance(raw.get("session_config_overrides"), dict):
            raw["session_config_overrides"], _ = migrate_legacy_overrides(raw["session_config_overrides"])
    _validate_session_top_fields(raw)

    source_dir = raw.get("source_dir", "")
    track_dir = (raw.get("topology_dir") or source_dir) if raw.get("topology_applied") else source_dir
    tracks = [
        _deserialize_track(fname, os.path.join(track_dir, fname), tdata)
        for fname, tdata in raw.get("tracks", {}).items()
    ]

    output_tracks = [
        _deserialize_track(fname, tdata.get("filepath", fname), tdata, output=True)
        for fname, tdata in raw.get("output_tracks", {}).items()
    ]

    topology = _deser_topology(raw.get("topology"))
    transfer_manifest = [
        _deser_transfer_entry(e)
        for e in raw.get("transfer_manifest", [])
    ]

    gs_mode = raw.get("gain_staging_mode")
    if gs_mode is None:
        gs_mode = (
            GAIN_STAGING_PRESERVE_MIX
            if bool(raw.get("preserve_incoming_balance", True))
            else GAIN_STAGING_UNITY
        )
    if gs_mode not in VALID_GAIN_STAGING_MODES:
        raise ValueError(f"Invalid session field 'gain_staging_mode': {gs_mode!r}.")

    result = {
        "source_dir": source_dir,
        "active_config_preset": raw.get("active_config_preset", "Default"),
        "session_config": raw.get("session_config"),
        "session_config_overrides": raw.get("session_config_overrides"),
        "session_groups": raw.get("session_groups", []),
        "daw_state": raw.get("daw_state", {}),
        "tracks": tracks,
        "phase1_sources": raw.get("phase1_sources", {}),
        "output_tracks": output_tracks,
        "topology": topology,
        "transfer_manifest": transfer_manifest,
        "topology_applied": raw.get("topology_applied", False),
        "topology_dir": raw.get("topology_dir"),
        "prepare_state": raw.get("prepare_state", "none"),
        "prepare_errors": raw.get("prepare_errors", []),
        "output_gain_adjustments": raw.get("output_gain_adjustments", {}),
        "base_transfer_manifest": [
            _deser_transfer_entry(e)
            for e in raw.get("base_transfer_manifest", [])
        ],
        "recursive_scan": raw.get("recursive_scan", False),
        "preserve_incoming_balance": gs_mode == GAIN_STAGING_PRESERVE_MIX,
        "gain_staging_mode": gs_mode,
        "project_name": raw.get("project_name", ""),
        "active_daw_processor_id": raw.get("active_daw_processor_id"),
        "detection_triage": deserialize_triage_map(raw.get("detection_triage")),
        "rebalance_baseline": raw.get("rebalance_baseline"),
        "strict_phase_groups": deepcopy(raw.get("strict_phase_groups", [])),
        "dry_null_config": deepcopy(raw.get("dry_null_config")),
        "stem_print_taps": deepcopy(raw.get("stem_print_taps", [])),
        "migrated_from_v7": bool(raw.get("_migrated_from_v7", False)),
    }
    if "use_processed" in raw:
        result["use_processed"] = bool(raw["use_processed"])
    return result

def save_session(path: str, data: dict) -> None:
    """Serialise *data* to a ``.spsession`` JSON file at *path*.

    *data* is the raw dict assembled by the mainwindow (already plain-Python
    types except for ``TrackContext`` objects under ``"tracks"``).
    """
    payload = serialize_session_state(data)
    with atomic_writer(path) as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_session(path: str) -> dict:
    """Load and migrate a ``.spsession`` file.

    Returns a plain dict with keys:
    - ``source_dir`` (str)
    - ``active_config_preset`` (str)
    - ``session_config`` (dict | None)
    - ``session_groups`` (list)
    - ``daw_state`` (dict)
    - ``tracks`` (list[TrackContext]) — audio_data is None; filepath validated
    - ``project_name`` (str)

    Raises ``ValueError`` on version mismatch or missing required fields.
    Raises ``json.JSONDecodeError`` / ``OSError`` on file errors.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, dict) or not raw.get("source_dir"):
        raise ValueError("Session file is missing 'source_dir'.")

    return deserialize_session_state(raw)
