"""Pure-Python spectrogram constants and colormap control points (zero NumPy)."""

from __future__ import annotations

SPEC_N_FFT: int = 2048
SPEC_HOP: int = 512
SPEC_N_MELS: int = 256
SPEC_F_MIN: float = 20.0
SPEC_F_MAX: float = 22050.0
SPEC_DB_FLOOR: float = -80.0

SPECTROGRAM_COLORMAP_CONTROLS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "magma": (
        (0.0, (0, 0, 4)),
        (0.25, (81, 18, 124)),
        (0.5, (183, 55, 121)),
        (0.75, (254, 159, 109)),
        (1.0, (252, 253, 191)),
    ),
    "viridis": (
        (0.0, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.5, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.0, (253, 231, 37)),
    ),
    "grayscale": (
        (0.0, (0, 0, 0)),
        (1.0, (255, 255, 255)),
    ),
}


def spectrogram_colormap_rgb(name: str, idx: int) -> tuple[int, int, int]:
    """Interpolate one 8-bit RGB entry (0..255) for *name* without importing NumPy."""
    controls = SPECTROGRAM_COLORMAP_CONTROLS.get(name) or SPECTROGRAM_COLORMAP_CONTROLS["magma"]
    clamped = max(0, min(255, int(idx)))
    pos = clamped / 255.0
    if pos <= controls[0][0]:
        return controls[0][1]
    for i in range(len(controls) - 1):
        p0, c0 = controls[i]
        p1, c1 = controls[i + 1]
        if pos <= p1:
            t = 0.0 if p1 <= p0 else (pos - p0) / (p1 - p0)
            return (
                max(0, min(255, int(c0[0] + t * (c1[0] - c0[0])))),
                max(0, min(255, int(c0[1] + t * (c1[1] - c0[1])))),
                max(0, min(255, int(c0[2] + t * (c1[2] - c0[2])))),
            )
    return controls[-1][1]
