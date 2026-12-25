"""Session I/O subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .io import (
        load_session as load_session,
        save_session as save_session,
    )

__all__ = ["save_session", "load_session"]


def __getattr__(name: str) -> Any:
    if name == "save_session":
        from .io import save_session

        globals()[name] = save_session
        return save_session
    if name == "load_session":
        from .io import load_session

        globals()[name] = load_session
        return load_session
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
