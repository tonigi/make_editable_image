import cv2
import numpy as np

from editable_image.style import estimate_italic


def synthetic_strokes(shear: float) -> np.ndarray:
    mask = np.zeros((32, 100), dtype=np.uint8)
    for x in (12, 32, 52, 72):
        cv2.line(mask, (x, 27), (int(x + shear * 24), 3), 255, 3)
    return mask


def test_italic_estimation_uses_consistent_stroke_slant() -> None:
    assert not estimate_italic(synthetic_strokes(0))
    assert estimate_italic(synthetic_strokes(0.22))
