"""SessionPrep GUI package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .mainwindow import main as main

__all__ = ["main"]


def __getattr__(name: str) -> Any:
    if name == "main":
        from .mainwindow import main

        globals()[name] = main
        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
