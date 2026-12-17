from __future__ import annotations

from typing import Any

from ..daw_processor import DawProcessor
from .protools import ProToolsDawProcessor
from .dawproject import DawProjectDawProcessor
from .reaper import ReaperDawProcessor
from .logic import LogicDawProcessor
from .studiopro import StudioProDawProcessor
from .cubase import CubaseDawProcessor


def default_daw_processors() -> list[DawProcessor]:
    """Returns all built-in DAW processors (for config schema / preferences)."""
    return [
        ProToolsDawProcessor(),
        DawProjectDawProcessor(),
        ReaperDawProcessor(),
        LogicDawProcessor(),
        StudioProDawProcessor(),
        CubaseDawProcessor(),
    ]


def create_runtime_daw_processors(
    flat_config: dict[str, Any],
    *,
    include_disabled: bool = False,
) -> list[DawProcessor]:
    """Create configured processor instances for runtime use.

    Pro Tools, DAWproject, and REAPER expand into one instance per configured
    template (plus an optional Blank REAPER Project instance). Processors that
    are disabled via their ``*_enabled`` config key are excluded unless
    requested for reconciling template state.
    """
    processors: list[DawProcessor] = []

    for pt_inst in ProToolsDawProcessor.create_instances(flat_config):
        pt_inst.configure(flat_config)
        if include_disabled or pt_inst.enabled:
            processors.append(pt_inst)

    for dp_inst in DawProjectDawProcessor.create_instances(flat_config):
        dp_inst.configure(flat_config)
        if include_disabled or dp_inst.enabled:
            processors.append(dp_inst)

    for rp_inst in ReaperDawProcessor.create_instances(flat_config):
        rp_inst.configure(flat_config)
        if include_disabled or rp_inst.enabled:
            processors.append(rp_inst)

    for lp_inst in LogicDawProcessor.create_instances(flat_config):
        lp_inst.configure(flat_config)
        if include_disabled or lp_inst.enabled:
            processors.append(lp_inst)

    for sp_inst in StudioProDawProcessor.create_instances(flat_config):
        sp_inst.configure(flat_config)
        if include_disabled or sp_inst.enabled:
            processors.append(sp_inst)

    for cb_inst in CubaseDawProcessor.create_instances(flat_config):
        cb_inst.configure(flat_config)
        if include_disabled or cb_inst.enabled:
            processors.append(cb_inst)

    return processors
