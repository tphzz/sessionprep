"""Waveform display subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .compute import (
        SPECTROGRAM_COLORMAPS as SPECTROGRAM_COLORMAPS,
        WaveformLoadWorker as WaveformLoadWorker,
    )
    from .detach import (
        DetachedWaveformWindow as DetachedWaveformWindow,
        WaveformDetachController as WaveformDetachController,
    )
    from .panel import WaveformPanel as WaveformPanel
    from .widget import WaveformWidget as WaveformWidget

__all__ = [
    "WaveformWidget",
    "WaveformPanel",
    "DetachedWaveformWindow",
    "WaveformDetachController",
    "WaveformLoadWorker",
    "SPECTROGRAM_COLORMAPS",
]

_DETACH_EXPORTS = frozenset({"DetachedWaveformWindow", "WaveformDetachController"})
_COMPUTE_EXPORTS = frozenset({"WaveformLoadWorker", "SPECTROGRAM_COLORMAPS"})


def __getattr__(name: str) -> Any:
    if name == "WaveformWidget":
        from .widget import WaveformWidget

        globals()[name] = WaveformWidget
        return WaveformWidget
    if name == "WaveformPanel":
        from .panel import WaveformPanel

        globals()[name] = WaveformPanel
        return WaveformPanel
    if name in _DETACH_EXPORTS:
        from . import detach as _detach

        value = getattr(_detach, name)
        globals()[name] = value
        return value
    if name in _COMPUTE_EXPORTS:
        from . import compute as _compute

        value = getattr(_compute, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
