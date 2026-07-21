from __future__ import annotations

import numpy as np

from editable_image.inpaint import opencv_inpaint
from editable_image.masking import build_mask
from editable_image.models import Box, DocumentSpec, Point, RectGeometry, ShapeRegion


def test_mask_is_local_and_inpainting_preserves_unmasked_pixels(
    rgba_image: np.ndarray, document: DocumentSpec
) -> None:
    mask = build_mask(rgba_image, document)
    assert np.count_nonzero(mask[20:53, 18:108]) > 100
    assert np.count_nonzero(mask[:10]) == 0
    assert np.count_nonzero(mask[:, 130:]) == 0

    restored = opencv_inpaint(rgba_image, mask)
    assert np.array_equal(restored[mask == 0], rgba_image[mask == 0])


def test_disabled_region_produces_empty_mask(rgba_image: np.ndarray, document: DocumentSpec) -> None:
    document.regions[0].remove_text = False
    assert not np.any(build_mask(rgba_image, document))


def test_shape_source_contour_is_included_in_removal_mask(
    rgba_image: np.ndarray, document: DocumentSpec
) -> None:
    document.regions[0].remove_text = False
    document.shapes = [
        ShapeRegion(
            id="panel",
            confidence=0.9,
            geometry=RectGeometry(box=Box(x=20, y=15, width=80, height=45), rx=5, ry=5),
            source_contours=[
                [
                    Point(x=20, y=15),
                    Point(x=100, y=15),
                    Point(x=100, y=60),
                    Point(x=20, y=60),
                ]
            ],
        )
    ]

    mask = build_mask(rgba_image, document)

    assert mask[30, 50] == 255
    assert mask[5, 5] == 0
