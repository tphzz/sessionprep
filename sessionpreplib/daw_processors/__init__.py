"""Built-in DAW processors — lazy re-exports for fast startup (Nuitka-traceable)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..daw_processor import DawProcessor
from .config_specs import default_daw_config_params

if TYPE_CHECKING:
    from .ardour import ArdourDawProcessor
    from .cubase import CubaseDawProcessor
    from .dawproject import DawProjectDawProcessor
    from .logic import LogicDawProcessor
    from .protools import ProToolsDawProcessor
    from .reaper import ReaperDawProcessor
    from .studiopro import StudioProDawProcessor

__all__ = [
    "ArdourDawProcessor",
    "CubaseDawProcessor",
    "DawProjectDawProcessor",
    "LogicDawProcessor",
    "ProToolsDawProcessor",
    "ReaperDawProcessor",
    "StudioProDawProcessor",
    "create_runtime_daw_processors",
    "default_daw_config_params",
    "default_daw_processors",
]


def __getattr__(name: str) -> Any:
    """Resolve DAW processor classes lazily using static imports (Nuitka-traceable)."""
    value: Any
    if name == "ProToolsDawProcessor":
        from .protools import ProToolsDawProcessor

        value = ProToolsDawProcessor
    elif name == "DawProjectDawProcessor":
        from .dawproject import DawProjectDawProcessor

        value = DawProjectDawProcessor
    elif name == "ReaperDawProcessor":
        from .reaper import ReaperDawProcessor

        value = ReaperDawProcessor
    elif name == "LogicDawProcessor":
        from .logic import LogicDawProcessor

        value = LogicDawProcessor
    elif name == "StudioProDawProcessor":
        from .studiopro import StudioProDawProcessor

        value = StudioProDawProcessor
    elif name == "CubaseDawProcessor":
        from .cubase import CubaseDawProcessor

        value = CubaseDawProcessor
    elif name == "ArdourDawProcessor":
        from .ardour import ArdourDawProcessor

        value = ArdourDawProcessor
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def default_daw_processors() -> list[DawProcessor]:
    """Returns all built-in DAW processors (for config schema / preferences)."""
    from .ardour import ArdourDawProcessor
    from .cubase import CubaseDawProcessor
    from .dawproject import DawProjectDawProcessor
    from .logic import LogicDawProcessor
    from .protools import ProToolsDawProcessor
    from .reaper import ReaperDawProcessor
    from .studiopro import StudioProDawProcessor

    return [
        ProToolsDawProcessor(),
        DawProjectDawProcessor(),
        ReaperDawProcessor(),
        LogicDawProcessor(),
        StudioProDawProcessor(),
        CubaseDawProcessor(),
        ArdourDawProcessor(),
    ]


def create_runtime_daw_processors(
    flat_config: dict[str, Any],
    *,
    include_disabled: bool = False,
) -> list[DawProcessor]:
    """Create configured processor instances for runtime use.

    Each DAW expands into one instance per configured template (plus an optional
    Blank Project instance). Processors disabled via their ``*_enabled`` config
    key are excluded unless requested for reconciling template state.
    """
    from .ardour import ArdourDawProcessor
    from .cubase import CubaseDawProcessor
    from .dawproject import DawProjectDawProcessor
    from .logic import LogicDawProcessor
    from .protools import ProToolsDawProcessor
    from .reaper import ReaperDawProcessor
    from .studiopro import StudioProDawProcessor

    processors: list[DawProcessor] = []
    for cls in (
        ProToolsDawProcessor,
        DawProjectDawProcessor,
        ReaperDawProcessor,
        LogicDawProcessor,
        StudioProDawProcessor,
        CubaseDawProcessor,
        ArdourDawProcessor,
    ):
        for inst in cls.create_instances(flat_config):
            inst.configure(flat_config)
            if include_disabled or inst.enabled:
                processors.append(inst)
    return processors
