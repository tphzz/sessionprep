"""Thread-safe bounded LRU cache for verified solver-input SignalFlowGraph results."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import math
import os
import threading
from typing import Any

from .models import (
    HostGainLimits,
    MixerSession,
    MixerTrack,
    STREAM_METER_VERSION,
    SignalFlowEdge,
    SignalFlowGraph,
    TrimPluginInfo,
    TrimPolicyConfig,
)

_SF_CACHE_MAXSIZE = 8
_SF_CACHE_LOCK = threading.Lock()
_SF_CACHE: OrderedDict[str, SignalFlowGraph] = OrderedDict()
_BASELINE_CACHE_MAXSIZE = 8
_BASELINE_CACHE: OrderedDict[str, tuple[dict[str, Any], Any]] = OrderedDict()
_SOLVER_CACHE_VERSION = "v14.0"
_STREAM_METER_CACHE_VERSION = STREAM_METER_VERSION

_CACHE_CONFIG_KEYS: tuple[str, ...] = (
    "target_peak",
    "target_rms",
    "max_gain_db",
    "fader_headroom_mode",
    "fader_headroom_db",
    "fader_post_headroom_enabled",
    "fader_post_max_peak_db",
    "fader_rebalance_mode",
    "fader_outlier_headroom_db",
    "fader_rebalance_outlier_relax",
    "fader_strict_bus_relaxation",
    "_rebalance_solver_mode",
    "_clip_gain_quant_margin_db",
    "anchor",
    "dbfs_convention",
    "window",
    "stereo_mode",
    "gate_relative_db",
    "rms_anchor",
    "rms_percentile",
)


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return round(fv, 6) if math.isfinite(fv) else None


def _extract_entry_filepath(entry: Any) -> str | None:
    """Extract media filepath from DAW ``leaf_entries`` tuple shapes."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, tuple) and entry:
        first = entry[0]
        if isinstance(first, str):
            return first
        if len(entry) >= 2:
            second = entry[1]
            fp = getattr(second, "filepath", None)
            if isinstance(fp, str):
                return fp
        fp = getattr(first, "filepath", None)
        if isinstance(fp, str):
            return fp
    fp = getattr(entry, "filepath", None)
    return fp if isinstance(fp, str) else None


def _entry_has_unverified_ram_audio(entry: Any, real_fp: str, st: os.stat_result) -> bool:
    """Return True if *entry* carries in-memory ``audio_data`` not proven to match disk *st*."""
    track = entry[0] if (isinstance(entry, tuple) and entry) else entry
    if getattr(track, "audio_data", None) is None:
        return False
    track_fp = getattr(track, "filepath", None)
    if not isinstance(track_fp, str) or not track_fp:
        return True
    try:
        same_src = os.path.normcase(os.path.realpath(track_fp)) == real_fp
    except OSError:
        return True
    if not same_src:
        return False
    src_sig = getattr(track, "source_file_signature", None)
    return src_sig != (int(st.st_size), int(st.st_mtime_ns))


def leaf_file_signatures_from_entries(
    leaf_entries: Mapping[str, Any] | None,
) -> dict[str, tuple[str, int, int]] | None:
    """Stat every filepath in *leaf_entries*; return ``None`` if unreadable or unverified RAM audio."""
    if not leaf_entries:
        return {}
    sigs: dict[str, tuple[str, int, int]] = {}
    for key, entry in leaf_entries.items():
        fp = _extract_entry_filepath(entry)
        if not fp:
            return None
        try:
            real = os.path.normcase(os.path.realpath(fp))
            st = os.stat(fp)
        except OSError:
            return None
        if _entry_has_unverified_ram_audio(entry, real, st):
            return None
        sigs[str(key).lower()] = (real, int(st.st_mtime_ns), int(st.st_size))
    return sigs


def _serialize_trim_info(info: TrimPluginInfo | None) -> list[Any] | None:
    if info is None:
        return None
    q_name = getattr(info.quantize_db, "__qualname__", None) if info.quantize_db is not None else None
    return [
        info.plugin_id,
        info.plugin_name,
        _finite_or_none(info.gain_db),
        _finite_or_none(info.min_db),
        _finite_or_none(info.max_db),
        bool(info.is_active),
        bool(info.is_bypassed),
        bool(info.is_clean_donor),
        int(info.precision_decimals),
        q_name,
        bool(info.pre_slot_a),
    ]


def _serialize_trim_policy(policy: TrimPolicyConfig | None) -> dict[str, Any] | None:
    if policy is None:
        return None
    return {
        "preferred_plugin_id": policy.preferred_plugin_id,
        "preferred_plugin_label": policy.preferred_plugin_label,
        "slot_label": policy.slot_label,
        "next_slot_label": policy.next_slot_label,
        "pre_slot_a": bool(policy.pre_slot_a),
        "auto_choice_label": policy.auto_choice_label,
        "alternative_hint": policy.alternative_hint,
        "donors": sorted((k, _serialize_trim_info(v)) for k, v in policy.donor_by_format.items()),
        "compat": sorted((k, sorted(v)) for k, v in policy.compatible_existing_ids.items()),
    }


def _serialize_track(trk: MixerTrack, *, has_gains_fader: bool = False) -> list[Any]:
    is_leaf = trk.track_type in ("Audio", "Instrument")
    insp = None if is_leaf else trk.slot_a_inspection
    insp_ser = (
        [insp.status, insp.plugin_id, insp.plugin_name, _serialize_trim_info(insp.trim_info), insp.detail_reason]
        if insp is not None else None
    )
    pan_l = _finite_or_none(trk.pan_left)
    pan_r = _finite_or_none(trk.pan_right)
    if trk.format == "Mono" and pan_l is None:
        pan_l = 0.0
    elif trk.format != "Mono" and pan_l is None and pan_r is None:
        pan_l, pan_r = -100.0, 100.0
    out_bus_key: Any = (
        trk.output_bus
        if (trk.track_type == "Master" and trk.output_bus and not trk.output_bus.startswith("__"))
        else bool(trk.output_bus)
    )
    return [
        trk.name,
        trk.track_type,
        trk.format,
        out_bus_key,
        "" if is_leaf else trk.parent_folder,
        None if (is_leaf and has_gains_fader) else _finite_or_none(trk.volume_db),
        pan_l,
        pan_r,
        _finite_or_none(trk.stereo_balance),
        bool(trk.is_muted),
        bool(trk.is_inactive),
        _finite_or_none(trk.vca_offset_db),
        [
            [ins.slot_index, ins.plugin_name, bool(ins.is_active), bool(ins.is_bypassed), ins.plugin_identifier]
            for ins in trk.inserts
        ],
        [
            [s.destination_bus, s.slot, _finite_or_none(s.volume_db), bool(s.is_muted), bool(s.is_pre_fader)]
            for s in trk.sends
        ],
        _serialize_trim_info(trk.slot_a_trim),
        insp_ser,
        _finite_or_none(trk.pan_law_db),
        trk.pan_law_compensated,
    ]


def _serialize_host_limits(limits: HostGainLimits) -> list[float]:
    return [
        limits.fader_min_db,
        limits.fader_max_db,
        limits.clip_gain_min_db,
        limits.clip_gain_max_db,
        limits.leaf_trim_min_db,
        limits.leaf_trim_max_db,
        limits.leaf_shift_floor_db,
        limits.parallel_inf_db,
    ]


def build_signal_flow_cache_key(
    mixer: MixerSession,
    edges: Sequence[SignalFlowEdge],
    gains_map: Mapping[str, tuple[float, ...]],
    leaf_file_signatures: Mapping[str, tuple[str, int, int] | None],
    overrides_map: Mapping[str, float],
    cfg: Mapping[str, Any],
    *,
    host_limits: HostGainLimits,
    eff_pan_law: float,
    pan_law_compensated: bool,
    stage_bus_faders: bool,
    attenuate_only: bool,
    include_sends: bool,
    allow_leaf_convergence: bool,
    extra_fingerprint: Mapping[str, Any] | None = None,
) -> str | None:
    """Compute a deterministic SHA-256 digest of all solver inputs (invariant to synthetic bus IDs)."""
    sigs_lc = {str(k).lower(): v for k, v in leaf_file_signatures.items()}
    if any(sig is None for sig in sigs_lc.values()):
        return None
    if any(lk not in sigs_lc for lk in gains_map):
        return None
    edge_rows = sorted(
        (e.source, e.target, e.kind, e.send_slot, _finite_or_none(e.send_volume_db), bool(e.is_pre_fader))
        for e in edges
    )
    donors = (
        sorted((k, _serialize_trim_info(v)) for k, v in mixer.donor_trim_by_format.items())
        if mixer.donor_trim_by_format else None
    )
    non_leaves = [_serialize_track(t) for t in mixer.tracks if t.track_type not in ("Audio", "Instrument")]
    leaves = sorted(
        (
            _serialize_track(t, has_gains_fader=(len(gains_map.get(t.name.lower(), ())) >= 2))
            for t in mixer.tracks
            if t.track_type in ("Audio", "Instrument")
        ),
        key=lambda row: str(row[0]).lower(),
    )
    payload: dict[str, Any] = {
        "v": 3,
        "solver_v": _SOLVER_CACHE_VERSION,
        "meter_v": _STREAM_METER_CACHE_VERSION,
        "sr": int(mixer.sample_rate),
        "tracks": non_leaves,
        "leaves": leaves,
        "edges": edge_rows,
        "donors": donors,
        "policy": _serialize_trim_policy(mixer.trim_policy),
        "gains": sorted((k, [_finite_or_none(x) for x in v]) for k, v in gains_map.items()),
        "files": sorted((k, list(v)) for k, v in sigs_lc.items() if v is not None),
        "overrides": sorted((k, _finite_or_none(v)) for k, v in overrides_map.items()),
        "limits": _serialize_host_limits(host_limits),
        "pan_law": _finite_or_none(eff_pan_law),
        "pan_comp": bool(pan_law_compensated),
        "stage_buses": bool(stage_bus_faders),
        "attenuate_only": bool(attenuate_only),
        "include_sends": bool(include_sends),
        "allow_conv": bool(allow_leaf_convergence),
        "cfg": {k: cfg.get(k) for k in _CACHE_CONFIG_KEYS},
        "extra": dict(extra_fingerprint) if extra_fingerprint else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def get_cached_signal_flow(key: str) -> SignalFlowGraph | None:
    """Return a deep copy of the cached :class:`SignalFlowGraph` for *key*, or ``None``."""
    with _SF_CACHE_LOCK:
        hit = _SF_CACHE.get(key)
        if hit is None:
            return None
        _SF_CACHE.move_to_end(key)
        return copy.deepcopy(hit)


def store_cached_signal_flow(key: str, graph: SignalFlowGraph) -> None:
    """Store a deep copy of *graph* under *key* in the bounded LRU cache."""
    snapshot = copy.deepcopy(graph)
    with _SF_CACHE_LOCK:
        _SF_CACHE[key] = snapshot
        _SF_CACHE.move_to_end(key)
        while len(_SF_CACHE) > _SF_CACHE_MAXSIZE:
            _SF_CACHE.popitem(last=False)


def get_cached_v13_baseline(key: str) -> tuple[dict[str, Any], Any] | None:
    """Return a copy of cached v13 baseline ``(measurements, diagnostics)`` for *key*."""
    with _SF_CACHE_LOCK:
        hit = _BASELINE_CACHE.get(key)
        if hit is None:
            return None
        _BASELINE_CACHE.move_to_end(key)
        meas, diag = hit
        return dict(meas), copy.deepcopy(diag)


def store_cached_v13_baseline(key: str, measurements: Mapping[str, Any], diagnostics: Any) -> None:
    """Store immutable v13 baseline ``(measurements, diagnostics)`` in the bounded LRU cache."""
    snap = (dict(measurements), copy.deepcopy(diagnostics))
    with _SF_CACHE_LOCK:
        _BASELINE_CACHE[key] = snap
        _BASELINE_CACHE.move_to_end(key)
        while len(_BASELINE_CACHE) > _BASELINE_CACHE_MAXSIZE:
            _BASELINE_CACHE.popitem(last=False)


def clear_signal_flow_cache() -> None:
    """Evict all cached :class:`SignalFlowGraph` and baseline-stream entries."""
    with _SF_CACHE_LOCK:
        _SF_CACHE.clear()
        _BASELINE_CACHE.clear()
