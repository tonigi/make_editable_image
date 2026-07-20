import cv2
import numpy as np

from editable_image.style import estimate_italic, snap_sizes_to_distribution_peaks


def synthetic_strokes(shear: float) -> np.ndarray:
    mask = np.zeros((32, 100), dtype=np.uint8)
    for x in (12, 32, 52, 72):
        cv2.line(mask, (x, 27), (int(x + shear * 24), 3), 255, 3)
    return mask


def test_italic_estimation_uses_consistent_stroke_slant() -> None:
    assert not estimate_italic(synthetic_strokes(0))
    assert estimate_italic(synthetic_strokes(0.22))


def test_font_sizes_snap_to_supported_distribution_peaks() -> None:
    sizes = [15, 15.5, 16, 16.5, 23.5, 24, 24.5, 42]

    assert snap_sizes_to_distribution_peaks(sizes) == [
        16,
        16,
        16,
        16,
        24,
        24,
        24,
        42,
    ]


def test_font_size_snapping_leaves_isolated_sizes_unchanged() -> None:
    assert snap_sizes_to_distribution_peaks([12, 40]) == [12, 40]
    assert snap_sizes_to_distribution_peaks([18]) == [18]
