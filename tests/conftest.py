from __future__ import annotations

import numpy as np
import pytest

from editable_image.image_io import LoadedImage
from editable_image.models import Box, Canvas, DocumentSpec, Point, TextRegion, TextStyle
from editable_image.pipeline import ProcessResult


@pytest.fixture
def rgba_image() -> np.ndarray:
    image = np.full((80, 180, 4), 255, dtype=np.uint8)
    image[25:48, 22:100, :3] = 20
    return image


@pytest.fixture
def document() -> DocumentSpec:
    return DocumentSpec(
        source_name="sample image.png",
        canvas=Canvas(width=180, height=80),
        regions=[
            TextRegion(
                id="text-one",
                text="A & B < C",
                confidence=0.91,
                source_quad=[
                    Point(x=20, y=20),
                    Point(x=105, y=20),
                    Point(x=105, y=52),
                    Point(x=20, y=52),
                ],
                overlay_box=Box(x=20, y=20, width=85, height=32),
                style=TextStyle(font_family="Lato", font_size=24, font_weight=700),
            )
        ],
    )


@pytest.fixture
def process_result(rgba_image: np.ndarray, document: DocumentSpec) -> ProcessResult:
    loaded = LoadedImage(rgba=rgba_image, icc_profile=None, source_format="PNG")
    mask = np.zeros(rgba_image.shape[:2], dtype=np.uint8)
    mask[22:50, 18:108] = 255
    background = rgba_image.copy()
    background[mask > 0] = 255
    return ProcessResult(loaded, document, mask, background)
