"""DAW-agnostic signal-flow DAG reconstruction, gain-staging math, balance validation, and Trim codecs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analysis import (
        CANVAS_PAD_X,
        CANVAS_PAD_Y,
        COLUMN_GAP_X,
        COLUMN_TITLES,
        COLUMN_WIDTHS,
        ROW_GAP_Y,
        BalanceValidationReport,
        GraphLayoutEdge,
        GraphLayoutNode,
        PathTraceResult,
        PreFaderSendCaveat,
        SignalFlowGraphLayout,
        compute_signal_flow_graph_layout,
        trace_signal_flow_path,
        validate_signal_flow_balance,
    )
    from .cache import (
        clear_signal_flow_cache,
        leaf_file_signatures_from_entries,
    )
    from .math import (
        compute_bus_target_fader,
        compute_unconstrained_bus_gain,
        normalize_track_gain_method,
        pan_gains,
        planned_normalization_gains,
        resolve_effective_gain_mode,
        resolve_track_staging,
        signal_flow_attenuate_only,
    )
    from .models import (
        AUDIO_TRACK_TYPES,
        DAWPROJECT_GAIN_LIMITS,
        GAIN_MODE_CLIP_AND_FADER,
        GAIN_MODE_CLIP_UNITY,
        GAIN_MODE_FADER_ONLY,
        GAIN_MODE_NONE,
        GAIN_MODE_TRIM_AND_FADER,
        GAIN_MODE_TRIM_UNITY,
        PROTOOLS_GAIN_LIMITS,
        TRACK_GAIN_METHOD_CLIP,
        TRACK_GAIN_METHOD_TRIM,
        VALID_GAIN_MODES,
        VALID_TRACK_GAIN_METHODS,
        HostGainLimits,
        LeafAudioInput,
        MixerInsert,
        MixerSend,
        MixerSession,
        MixerTrack,
        SignalFlowEdge,
        SignalFlowGraph,
        SignalFlowNode,
        TrackStagingPlan,
        TrimPluginInfo,
        protools_host_limits,
    )
    from .solver import build_signal_flow
    from .v13_runner import (
        build_session_leaf_metadata,
        extract_session_leaf_metadata,
        extract_session_phase3_specs,
    )
    from .trim_codecs import (
        MAX_PLUGIN_PAYLOAD_BYTES,
        PROTILITY_CLEAN_DEFAULTS,
        PROTILITY_MAX_DB,
        PROTILITY_MIN_DB,
        TRACKCONTROL_MAX_DB,
        TRACKCONTROL_MIN_DB,
        TRIM_PLUGIN_TIE_ORDER,
        decode_trackcontrol_dgct_zip,
        decompress_bounded,
        extract_trackcontrol_gain,
        extract_trackcontrol_state,
        f32_round,
        norm_zero,
        patch_protility_vc2_xml,
        patch_trackcontrol_dgct_zip,
        protility_db_to_norm,
        read_protility_vc2_state,
        read_protility_vc2_xml,
        select_preferred_trim_donor,
        trackcontrol_db_to_norm,
        trackcontrol_norm_to_db,
        update_trackcontrol_json,
    )
    from .trim_policy import (
        Slot1Action,
        Slot1Inspection,
        Slot1Status,
        Slot1TrimDecision,
        TrimPolicyConfig,
        default_trim_policy_for_session,
        evaluate_bus_slot1_trim,
        format_blocked_buses_error,
        format_slot1_blocked_message,
        has_active_non_trim_inserts,
        has_non_trim_inserts,
        inspect_track_slot1,
        matches_preferred_trim,
    )

_ANALYSIS_EXPORTS = frozenset({
    "CANVAS_PAD_X",
    "CANVAS_PAD_Y",
    "COLUMN_GAP_X",
    "COLUMN_TITLES",
    "COLUMN_WIDTHS",
    "ROW_GAP_Y",
    "BalanceValidationReport",
    "GraphLayoutEdge",
    "GraphLayoutNode",
    "PathTraceResult",
    "PreFaderSendCaveat",
    "SignalFlowGraphLayout",
    "compute_signal_flow_graph_layout",
    "trace_signal_flow_path",
    "validate_signal_flow_balance",
})

_CACHE_EXPORTS = frozenset({
    "clear_signal_flow_cache",
    "leaf_file_signatures_from_entries",
})

_MATH_EXPORTS = frozenset({
    "compute_bus_target_fader",
    "compute_unconstrained_bus_gain",
    "pan_gains",
    "planned_normalization_gains",
    "resolve_effective_gain_mode",
    "resolve_track_staging",
    "signal_flow_attenuate_only",
})

_MODELS_EXPORTS = frozenset({
    "AUDIO_TRACK_TYPES",
    "DAWPROJECT_GAIN_LIMITS",
    "GAIN_MODE_CLIP_AND_FADER",
    "GAIN_MODE_CLIP_UNITY",
    "GAIN_MODE_FADER_ONLY",
    "GAIN_MODE_NONE",
    "GAIN_MODE_TRIM_AND_FADER",
    "GAIN_MODE_TRIM_UNITY",
    "PROTOOLS_GAIN_LIMITS",
    "TRACK_GAIN_METHOD_CLIP",
    "TRACK_GAIN_METHOD_TRIM",
    "VALID_GAIN_MODES",
    "VALID_TRACK_GAIN_METHODS",
    "HostGainLimits",
    "LeafAudioInput",
    "MixerInsert",
    "MixerSend",
    "MixerSession",
    "MixerTrack",
    "SignalFlowEdge",
    "SignalFlowGraph",
    "SignalFlowNode",
    "TrackStagingPlan",
    "TrimPluginInfo",
    "normalize_track_gain_method",
    "protools_host_limits",
})

_TRIM_POLICY_EXPORTS = frozenset({
    "Slot1Action",
    "Slot1Inspection",
    "Slot1Status",
    "Slot1TrimDecision",
    "TrimPolicyConfig",
    "default_trim_policy_for_session",
    "evaluate_bus_slot1_trim",
    "format_blocked_buses_error",
    "format_slot1_blocked_message",
    "has_active_non_trim_inserts",
    "has_non_trim_inserts",
    "inspect_track_slot1",
    "matches_preferred_trim",
})

_TRIM_CODECS_EXPORTS = frozenset({
    "MAX_PLUGIN_PAYLOAD_BYTES",
    "PROTILITY_CLEAN_DEFAULTS",
    "PROTILITY_MAX_DB",
    "PROTILITY_MIN_DB",
    "TRACKCONTROL_MAX_DB",
    "TRACKCONTROL_MIN_DB",
    "TRIM_PLUGIN_TIE_ORDER",
    "decode_trackcontrol_dgct_zip",
    "decompress_bounded",
    "extract_trackcontrol_gain",
    "extract_trackcontrol_state",
    "f32_round",
    "norm_zero",
    "patch_protility_vc2_xml",
    "patch_trackcontrol_dgct_zip",
    "protility_db_to_norm",
    "read_protility_vc2_state",
    "read_protility_vc2_xml",
    "select_preferred_trim_donor",
    "trackcontrol_db_to_norm",
    "trackcontrol_norm_to_db",
    "update_trackcontrol_json",
})

__all__ = [
    "AUDIO_TRACK_TYPES",
    "BalanceValidationReport",
    "CANVAS_PAD_X",
    "CANVAS_PAD_Y",
    "COLUMN_GAP_X",
    "COLUMN_TITLES",
    "COLUMN_WIDTHS",
    "DAWPROJECT_GAIN_LIMITS",
    "GAIN_MODE_CLIP_AND_FADER",
    "GAIN_MODE_CLIP_UNITY",
    "GAIN_MODE_FADER_ONLY",
    "GAIN_MODE_NONE",
    "GAIN_MODE_TRIM_AND_FADER",
    "GAIN_MODE_TRIM_UNITY",
    "GraphLayoutEdge",
    "GraphLayoutNode",
    "HostGainLimits",
    "LeafAudioInput",
    "MAX_PLUGIN_PAYLOAD_BYTES",
    "MixerInsert",
    "MixerSend",
    "MixerSession",
    "MixerTrack",
    "PROTOOLS_GAIN_LIMITS",
    "PROTILITY_CLEAN_DEFAULTS",
    "PROTILITY_MAX_DB",
    "PROTILITY_MIN_DB",
    "PathTraceResult",
    "PreFaderSendCaveat",
    "ROW_GAP_Y",
    "SignalFlowEdge",
    "SignalFlowGraph",
    "SignalFlowGraphLayout",
    "SignalFlowNode",
    "Slot1Action",
    "Slot1Inspection",
    "Slot1Status",
    "Slot1TrimDecision",
    "TRACKCONTROL_MAX_DB",
    "TRACKCONTROL_MIN_DB",
    "TRACK_GAIN_METHOD_CLIP",
    "TRACK_GAIN_METHOD_TRIM",
    "TRIM_PLUGIN_TIE_ORDER",
    "TrackStagingPlan",
    "TrimPluginInfo",
    "TrimPolicyConfig",
    "VALID_GAIN_MODES",
    "VALID_TRACK_GAIN_METHODS",
    "build_session_leaf_metadata",
    "build_signal_flow",
    "clear_signal_flow_cache",
    "compute_bus_target_fader",
    "compute_signal_flow_graph_layout",
    "compute_unconstrained_bus_gain",
    "decode_trackcontrol_dgct_zip",
    "decompress_bounded",
    "default_trim_policy_for_session",
    "evaluate_bus_slot1_trim",
    "extract_session_leaf_metadata",
    "extract_session_phase3_specs",
    "extract_trackcontrol_gain",
    "extract_trackcontrol_state",
    "f32_round",
    "format_blocked_buses_error",
    "format_slot1_blocked_message",
    "has_active_non_trim_inserts",
    "has_non_trim_inserts",
    "inspect_track_slot1",
    "leaf_file_signatures_from_entries",
    "matches_preferred_trim",
    "norm_zero",
    "normalize_track_gain_method",
    "pan_gains",
    "patch_protility_vc2_xml",
    "patch_trackcontrol_dgct_zip",
    "planned_normalization_gains",
    "protools_host_limits",
    "protility_db_to_norm",
    "read_protility_vc2_state",
    "read_protility_vc2_xml",
    "resolve_effective_gain_mode",
    "resolve_track_staging",
    "select_preferred_trim_donor",
    "signal_flow_attenuate_only",
    "trace_signal_flow_path",
    "trackcontrol_db_to_norm",
    "trackcontrol_norm_to_db",
    "update_trackcontrol_json",
    "validate_signal_flow_balance",
]


def __getattr__(name: str) -> Any:
    if name in _MODELS_EXPORTS:
        from . import models
        val = getattr(models, name)
    elif name in _CACHE_EXPORTS:
        from . import cache
        val = getattr(cache, name)
    elif name in _MATH_EXPORTS:
        from . import math
        val = getattr(math, name)
    elif name in _ANALYSIS_EXPORTS:
        from . import analysis
        val = getattr(analysis, name)
    elif name == "build_signal_flow":
        from . import solver
        val = solver.build_signal_flow
    elif name in ("build_session_leaf_metadata", "extract_session_leaf_metadata", "extract_session_phase3_specs"):
        from . import v13_runner
        val = getattr(v13_runner, name)
    elif name in _TRIM_POLICY_EXPORTS:
        from . import trim_policy
        val = getattr(trim_policy, name)
    elif name in _TRIM_CODECS_EXPORTS:
        from . import trim_codecs
        val = getattr(trim_codecs, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val
