"""SessionPrep Pro Tools ``.ptx`` compatibility facade re-exporting :mod:`ptxlib` plus Signal Flow adapters."""

from __future__ import annotations

import ptxlib as _ptxlib
from ptxlib import *  # noqa: F403

from .signal_flow import (
    LeafAudioInput as LeafAudioInput,
    SignalFlowEdge as SignalFlowEdge,
    SignalFlowGraph as SignalFlowGraph,
    SignalFlowNode as SignalFlowNode,
    build_annotated_signal_flow as build_annotated_signal_flow,
    pan_gains as pan_gains,
    ptx_to_mixer_session as ptx_to_mixer_session,
)
from .signal_flow_analysis import (
    BalanceValidationReport as BalanceValidationReport,
    GraphLayoutEdge as GraphLayoutEdge,
    GraphLayoutNode as GraphLayoutNode,
    PathTraceResult as PathTraceResult,
    PreFaderSendCaveat as PreFaderSendCaveat,
    SignalFlowGraphLayout as SignalFlowGraphLayout,
    compute_signal_flow_graph_layout as compute_signal_flow_graph_layout,
    trace_signal_flow_path as trace_signal_flow_path,
    validate_signal_flow_balance as validate_signal_flow_balance,
)

__all__ = sorted({
    *(name for name in _ptxlib.__all__ if name != "__version__"),
    "BalanceValidationReport",
    "GraphLayoutEdge",
    "GraphLayoutNode",
    "LeafAudioInput",
    "PathTraceResult",
    "PreFaderSendCaveat",
    "SignalFlowEdge",
    "SignalFlowGraph",
    "SignalFlowGraphLayout",
    "SignalFlowNode",
    "build_annotated_signal_flow",
    "compute_signal_flow_graph_layout",
    "pan_gains",
    "ptx_to_mixer_session",
    "trace_signal_flow_path",
    "validate_signal_flow_balance",
})
