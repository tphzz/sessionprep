"""Batch processing subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .controller import BatchQueueController as BatchQueueController
    from .manager import BatchManager as BatchManager
    from .panel import (
        BatchItem as BatchItem,
        BatchQueueDock as BatchQueueDock,
    )

__all__ = ["BatchItem", "BatchManager", "BatchQueueController", "BatchQueueDock"]

_PANEL_EXPORTS = frozenset({"BatchItem", "BatchQueueDock"})


def __getattr__(name: str) -> Any:
    if name == "BatchQueueController":
        from .controller import BatchQueueController

        globals()[name] = BatchQueueController
        return BatchQueueController
    if name == "BatchManager":
        from .manager import BatchManager

        globals()[name] = BatchManager
        return BatchManager
    if name in _PANEL_EXPORTS:
        from . import panel as _panel

        value = getattr(_panel, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
