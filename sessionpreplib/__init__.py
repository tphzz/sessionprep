"""SessionPrep core library — lazy top-level re-exports for fast startup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._version import __version__
    from .config import (
        ANALYSIS_PARAMS,
        ConfigChangeImpact,
        ConfigFieldError,
        ParamSpec,
        build_structured_defaults,
        classify_structured_config_change,
        default_config,
        flatten_structured_config,
        load_preset,
        merge_configs,
        save_preset,
        validate_config,
        validate_config_fields,
        validate_param_values,
        validate_structured_config,
    )
    from .daw_processor import DawProcessor
    from .daw_processors import default_daw_processors
    from .events import EventBus
    from .models import (
        DawCommand,
        DawCommandResult,
        JobStatus,
        ProcessorResult,
        SessionContext,
        SessionJob,
        SessionResult,
        Severity,
        TrackContext,
        DetectorResult,
    )
    from .pipeline import Pipeline
    from .reports import build_warnings, generate_report, save_json

__all__ = [
    "__version__",
    "Severity",
    "DetectorResult",
    "ProcessorResult",
    "DawCommand",
    "DawCommandResult",
    "DawProcessor",
    "default_daw_processors",
    "TrackContext",
    "SessionContext",
    "SessionResult",
    "SessionJob",
    "JobStatus",
    "Pipeline",
    "default_config",
    "merge_configs",
    "validate_config",
    "validate_config_fields",
    "validate_param_values",
    "validate_structured_config",
    "build_structured_defaults",
    "classify_structured_config_change",
    "flatten_structured_config",
    "load_preset",
    "save_preset",
    "ConfigFieldError",
    "ConfigChangeImpact",
    "ParamSpec",
    "ANALYSIS_PARAMS",
    "generate_report",
    "save_json",
    "build_warnings",
    "EventBus",
]

_MODEL_EXPORTS = frozenset({
    "Severity",
    "DetectorResult",
    "ProcessorResult",
    "DawCommand",
    "DawCommandResult",
    "TrackContext",
    "SessionContext",
    "SessionResult",
    "SessionJob",
    "JobStatus",
})

_CONFIG_EXPORTS = frozenset({
    "default_config",
    "merge_configs",
    "validate_config",
    "validate_config_fields",
    "validate_param_values",
    "validate_structured_config",
    "build_structured_defaults",
    "classify_structured_config_change",
    "flatten_structured_config",
    "load_preset",
    "save_preset",
    "ConfigFieldError",
    "ConfigChangeImpact",
    "ParamSpec",
    "ANALYSIS_PARAMS",
})

_REPORT_EXPORTS = frozenset({"generate_report", "save_json", "build_warnings"})


def __getattr__(name: str) -> Any:
    """Resolve top-level exports lazily using static imports (Nuitka-traceable)."""
    value: Any
    if name == "__version__":
        from ._version import __version__

        value = __version__
    elif name in _MODEL_EXPORTS:
        from . import models

        value = getattr(models, name)
    elif name in _CONFIG_EXPORTS:
        from . import config

        value = getattr(config, name)
    elif name in _REPORT_EXPORTS:
        from . import reports

        value = getattr(reports, name)
    elif name == "Pipeline":
        from .pipeline import Pipeline

        value = Pipeline
    elif name == "DawProcessor":
        from .daw_processor import DawProcessor

        value = DawProcessor
    elif name == "default_daw_processors":
        from .daw_processors import default_daw_processors

        value = default_daw_processors
    elif name == "EventBus":
        from .events import EventBus

        value = EventBus
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
