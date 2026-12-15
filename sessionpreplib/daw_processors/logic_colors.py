"""Calibrated RGB / hex color mapping to Logic Pro's 96-swatch track palette.

Logic Pro stores track and region colors as palette indices ``24..119`` arranged as
4 brightness rows (row 0 = darkest .. row 3 = lightest) x 24 hue columns (~15 deg/col,
with column 23 holding neutral grays). Calibrated empirically against real Logic Pro
``ProjectData`` ``COLOUR_AT`` bytes and Logic Pro arrange screenshots.
"""

from __future__ import annotations

import colorsys

LOGIC_PALETTE_MIN = 24
LOGIC_PALETTE_MAX = 119
_LOGIC_ROW_L = (0.24, 0.38, 0.54, 0.74)
_NEUTRAL_SATURATION_THRESHOLD = 0.14


def parse_hex_rgb(hex_color: str | None) -> tuple[int, int, int] | None:
    """Parse ``#RRGGBB`` or ``#AARRGGBB`` hex text into an ``(r, g, b)`` 0..255 tuple."""
    if not hex_color:
        return None
    raw = hex_color.strip().lstrip("#")
    if len(raw) == 8:
        raw = raw[2:]
    if len(raw) != 6:
        return None
    try:
        return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    except ValueError:
        return None


def rgb_to_logic_colour(rgb: tuple[int, int, int]) -> int:
    """Map an ``(r, g, b)`` 0..255 tuple to the nearest Logic Pro palette index (24..119)."""
    r, g, b = (max(0, min(255, int(c))) / 255.0 for c in rgb)
    h, l_val, s = colorsys.rgb_to_hls(r, g, b)
    if s < _NEUTRAL_SATURATION_THRESHOLD:
        col = 23
    else:
        col = int(round((h * 360.0) / 15.0)) % 24
        if col == 23 and h > 0.95:
            col = 0
    best_row = min(range(4), key=lambda row: abs(l_val - _LOGIC_ROW_L[row]))
    return LOGIC_PALETTE_MIN + best_row * 24 + col


def hex_to_logic_colour(hex_color: str | None) -> int | None:
    """Map a hex/ARGB color string directly to a Logic Pro palette index (24..119)."""
    rgb = parse_hex_rgb(hex_color)
    return rgb_to_logic_colour(rgb) if rgb is not None else None
