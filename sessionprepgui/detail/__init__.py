"""Detail view subpackage: report, playback, and track detail controller."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .controller import (
        TrackDetailController as TrackDetailController,
        resolve_audition_results as resolve_audition_results,
    )
    from .playback import PlaybackController as PlaybackController
    from .report import (
        render_summary_html as render_summary_html,
        render_track_detail_html as render_track_detail_html,
    )

__all__ = [
    "TrackDetailController",
    "resolve_audition_results",
    "render_track_detail_html",
    "render_summary_html",
    "PlaybackController",
]

_CONTROLLER_EXPORTS = frozenset({"TrackDetailController", "resolve_audition_results"})
_REPORT_EXPORTS = frozenset({"render_track_detail_html", "render_summary_html"})


def __getattr__(name: str) -> Any:
    if name in _CONTROLLER_EXPORTS:
        from . import controller as _controller

        value = getattr(_controller, name)
        globals()[name] = value
        return value
    if name in _REPORT_EXPORTS:
        from . import report as _report

        value = getattr(_report, name)
        globals()[name] = value
        return value
    if name == "PlaybackController":
        from .playback import PlaybackController

        globals()[name] = PlaybackController
        return PlaybackController
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
