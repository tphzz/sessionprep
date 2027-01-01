"""Analysis subpackage: session config/lifecycle controllers and background workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analysis_controller import (
        AnalysisPrepareController as AnalysisPrepareController,
        repair_settings_can_apply as repair_settings_can_apply,
    )
    from .config_controller import SessionConfigController as SessionConfigController
    from .persistence_controller import SessionPersistenceController as SessionPersistenceController
    from .worker import (
        AnalyzeWorker as AnalyzeWorker,
        AudioLoadWorker as AudioLoadWorker,
        DawCheckWorker as DawCheckWorker,
        DawFetchWorker as DawFetchWorker,
        PrepareWorker as PrepareWorker,
        SessionAssemblyWorker as SessionAssemblyWorker,
    )

__all__ = [
    "AnalysisPrepareController",
    "SessionConfigController",
    "SessionPersistenceController",
    "repair_settings_can_apply",
    "AudioLoadWorker",
    "AnalyzeWorker",
    "PrepareWorker",
    "DawCheckWorker",
    "DawFetchWorker",
    "SessionAssemblyWorker",
]

_ANALYSIS_EXPORTS = frozenset({"AnalysisPrepareController", "repair_settings_can_apply"})
_WORKER_EXPORTS = frozenset({
    "AudioLoadWorker",
    "AnalyzeWorker",
    "PrepareWorker",
    "DawCheckWorker",
    "DawFetchWorker",
    "SessionAssemblyWorker",
})


def __getattr__(name: str) -> Any:
    if name in _ANALYSIS_EXPORTS:
        from . import analysis_controller as _analysis_controller

        value = getattr(_analysis_controller, name)
        globals()[name] = value
        return value
    if name == "SessionConfigController":
        from .config_controller import SessionConfigController

        globals()[name] = SessionConfigController
        return SessionConfigController
    if name == "SessionPersistenceController":
        from .persistence_controller import SessionPersistenceController

        globals()[name] = SessionPersistenceController
        return SessionPersistenceController
    if name in _WORKER_EXPORTS:
        from . import worker as _worker

        value = getattr(_worker, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
