"""Track Layout tab subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .controller import TopologyController as TopologyController
    from .page import TopologyPage as TopologyPage

__all__ = ["TopologyController", "TopologyPage"]


def __getattr__(name: str) -> Any:
    if name == "TopologyController":
        from .controller import TopologyController

        globals()[name] = TopologyController
        return TopologyController
    if name == "TopologyPage":
        from .page import TopologyPage

        globals()[name] = TopologyPage
        return TopologyPage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
