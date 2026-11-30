# pylint: disable=cyclic-import
from .peak_capped_rms import PeakCappedRmsProcessor


def default_processors():
    """Returns all built-in audio processors."""
    return [
        PeakCappedRmsProcessor(),
    ]


__all__ = [
    "default_processors",
    "PeakCappedRmsProcessor",
]
