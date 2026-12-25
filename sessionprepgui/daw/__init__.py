"""Phase 3 (Session Assembly) subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .controller import SessionAssemblyController as SessionAssemblyController
    from .page import SessionAssemblyPage as SessionAssemblyPage

__all__ = ["SessionAssemblyController", "SessionAssemblyPage"]


def __getattr__(name: str) -> Any:
    if name == "SessionAssemblyController":
        from .controller import SessionAssemblyController

        globals()[name] = SessionAssemblyController
        return SessionAssemblyController
    if name == "SessionAssemblyPage":
        from .page import SessionAssemblyPage

        globals()[name] = SessionAssemblyPage
        return SessionAssemblyPage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
