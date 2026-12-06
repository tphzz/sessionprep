"""Pixel-level contrast, clipping, and narrow-marker tests for spectrogram detector overlays."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from sessionprepgui.waveform.overlay import draw_issue_overlays
from sessionpreplib.models import IssueLocation, Severity


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _max_channel_delta(c1: QColor, c2: QColor) -> int:
    return max(abs(c1.red() - c2.red()), abs(c1.green() - c2.green()), abs(c1.blue() - c2.blue()))


def _render_overlay_image(
    bg_rgb: tuple[int, int, int],
    issues: list[IssueLocation],
    *,
    display_mode: str = "spectrogram",
    x0: int = 40,
    width: int = 240,
    height: int = 120,
    view_start: int = 0,
    view_end: int = 1000,
    total_samples: int = 1000,
) -> QImage:
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    bg = QColor(*bg_rgb)
    img.fill(bg)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    try:
        draw_issue_overlays(
            painter,
            x0=x0,
            draw_w=width - x0,
            draw_h=float(height),
            view_start=view_start,
            view_end=view_end,
            total_samples=total_samples,
            issues=issues,
            enabled_overlays={i.label for i in issues},
            display_mode=display_mode,
            num_channels=1,
            mel_view_min=0.0,
            mel_view_max=100.0,
            linear_frequency=True,
        )
    finally:
        painter.end()
    return img


@pytest.mark.parametrize(
    "bg_rgb",
    [
        (0, 0, 4),        # magma floor (near-black)
        (254, 159, 109),  # magma orange (worst case for attention/amber)
        (252, 253, 191),  # magma hot peak (pale yellow)
        (59, 82, 139),    # viridis blue (worst case for info/blue)
        (253, 231, 37),   # viridis hot peak (bright yellow)
        (0, 0, 0),        # grayscale black
        (255, 255, 255),  # grayscale white
    ],
)
@pytest.mark.parametrize("severity", [Severity.PROBLEM, Severity.ATTENTION, Severity.INFO])
def test_spectrogram_cased_border_preserves_high_contrast_and_readable_interior(
    qapp, bg_rgb: tuple[int, int, int], severity: Severity
) -> None:
    issue = IssueLocation(
        sample_start=200,
        sample_end=700,
        channel=None,
        label="Subsonic Content",
        severity=severity,
        description="test",
        freq_min_hz=20.0,
        freq_max_hz=70.0,
    )
    img = _render_overlay_image(bg_rgb, [issue])
    bg = QColor(*bg_rgb)

    # Top border sits around y = 36 px (100 - 70 = 30% of 120 px)
    border_band_deltas = [
        _max_channel_delta(img.pixelColor(130, y), bg)
        for y in range(32, 41)
    ]
    assert max(border_band_deltas) >= 105

    # Interior pixel at center of box stays subtle so spectrogram texture remains legible
    interior = img.pixelColor(130, 66)
    assert _max_channel_delta(interior, bg) <= 45


@pytest.mark.parametrize("bg_rgb", [(0, 0, 0), (255, 255, 255)])
def test_spectrogram_narrow_marker_renders_cased_bar_on_black_and_white(
    qapp, bg_rgb: tuple[int, int, int]
) -> None:
    issue = IssueLocation(
        sample_start=500,
        sample_end=500,
        channel=None,
        label="Digital Clipping",
        severity=Severity.PROBLEM,
        description="test",
    )
    img = _render_overlay_image(bg_rgb, [issue])
    bg = QColor(*bg_rgb)
    # Sample x = 40 + 0.5 * 200 = 140; inspect horizontal cross-section at mid-height
    row_deltas = [_max_channel_delta(img.pixelColor(x, 60), bg) for x in range(136, 146)]
    assert max(row_deltas) >= 180


def test_spectrogram_overlay_clips_to_plot_rect_and_insets_bottom_edge(qapp) -> None:
    # Region extends far past left edge of zoomed viewport and touches 0 Hz bottom edge
    issue = IssueLocation(
        sample_start=0,
        sample_end=800,
        channel=None,
        label="Subsonic Content",
        severity=Severity.ATTENTION,
        description="test",
        freq_min_hz=0.0,
        freq_max_hz=30.0,
    )
    bg_rgb = (255, 255, 255)
    img = _render_overlay_image(
        bg_rgb,
        [issue],
        x0=40,
        view_start=300,
        view_end=600,
        total_samples=1000,
    )
    bg = QColor(*bg_rgb)

    # Zero bleed into the left frequency-axis margin [0, 40)
    for x in range(0, 40, 4):
        for y in range(0, 120, 10):
            assert img.pixelColor(x, y) == bg

    # Bottom border is inset inside [0, 120) so it remains clearly visible against white
    bottom_deltas = [_max_channel_delta(img.pixelColor(120, y), bg) for y in range(115, 120)]
    assert max(bottom_deltas) >= 150


def test_waveform_mode_overlay_remains_unchanged(qapp) -> None:
    issue = IssueLocation(
        sample_start=200,
        sample_end=700,
        channel=None,
        label="Digital Clipping",
        severity=Severity.PROBLEM,
        description="test",
    )
    bg_rgb = (30, 30, 30)
    img = _render_overlay_image(bg_rgb, [issue], display_mode="waveform", x0=0)
    # Top border at y=0 uses translucent red over #1e1e1e, with no black halo on y=1
    y1 = img.pixelColor(100, 1)
    assert y1.red() > bg_rgb[0]
