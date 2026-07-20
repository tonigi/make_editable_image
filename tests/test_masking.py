from __future__ import annotations

import numpy as np

from editable_image.inpaint import opencv_inpaint
from editable_image.masking import build_mask
from editable_image.models import DocumentSpec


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

