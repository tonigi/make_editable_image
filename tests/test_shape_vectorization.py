from __future__ import annotations

import cv2
import numpy as np

from editable_image.bitmap_extract import extract_bitmap_layers
from editable_image.models import (
    BitmapExtractor,
    Box,
    Canvas,
    DocumentSpec,
    Point,
    RectGeometry,
    ShapeRegion,
    ShapeStyle,
    SolidPaint,
)
from editable_image.shape_recognition import (
    arrow_candidates,
    arrow_color_masks,
    detect_shapes,
)


def test_detector_recovers_large_diagram_panel() -> None:
    image = np.full((360, 600, 4), 255, dtype=np.uint8)
    cv2.rectangle(image, (45, 55), (175, 315), (238, 246, 253, 255), -1)
    cv2.circle(image, (78, 88), 18, (45, 96, 155, 255), -1)
    image[155:235, 75:145, :3] = np.random.default_rng(7).integers(
        20, 230, size=(80, 70, 3), dtype=np.uint8
    )
    protected = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.rectangle(protected, (70, 75), (86, 101), 255, -1)

    shapes = detect_shapes(image, protected)

    panels = [shape for shape in shapes if shape.is_container]
    assert panels
    panel = min(panels, key=lambda item: abs(item.geometry.box.x - 45))
    assert isinstance(panel.geometry, RectGeometry)
    assert abs(panel.geometry.box.x - 45) <= 8
    assert abs(panel.geometry.box.y - 55) <= 8
    assert abs(panel.geometry.box.width - 130) <= 12
    assert abs(panel.geometry.box.height - 260) <= 12


def test_arrow_pass_recognizes_tip_and_tail_but_not_simple_polygons() -> None:
    image = np.full((240, 460, 3), 255, dtype=np.uint8)
    arrow = np.array(
        [
            [30, 95],
            [315, 95],
            [315, 72],
            [445, 120],
            [315, 168],
            [315, 145],
            [30, 145],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [arrow], (62, 98, 132))
    cv2.rectangle(image, (20, 20), (100, 60), (62, 98, 132), -1)
    cv2.fillPoly(
        image,
        [np.array([[350, 15], [430, 60], [350, 60]], dtype=np.int32)],
        (62, 98, 132),
    )
    protected = np.zeros(image.shape[:2], dtype=np.uint8)

    candidates = arrow_candidates(
        image,
        protected,
        arrow_color_masks(image, protected),
    )

    assert candidates
    assert all(candidate.shape.semantic_role == "arrow" for candidate in candidates)
    for candidate in candidates:
        x, y, width, height = cv2.boundingRect(cv2.findNonZero(candidate.mask))
        assert x < 50 and y > 70
        assert width > 400 and height > 80


def test_bitmap_content_is_kept_as_transparent_png_layer() -> None:
    image = np.full((160, 240, 4), 255, dtype=np.uint8)
    image[20:140, 20:220, :3] = (235, 244, 250)
    image[55:105, 85:155, :3] = (35, 80, 150)
    shape = ShapeRegion(
        id="panel",
        confidence=0.98,
        geometry=RectGeometry(box=Box(x=20, y=20, width=200, height=120), rx=8, ry=8),
        source_contours=[
            [
                Point(x=20, y=20),
                Point(x=220, y=20),
                Point(x=220, y=140),
                Point(x=20, y=140),
            ]
        ],
        style=ShapeStyle(fill=SolidPaint(color="#ebf4fa")),
        is_container=True,
    )
    document = DocumentSpec(
        version=2,
        source_name="diagram.png",
        canvas=Canvas(width=240, height=160),
        regions=[],
        shapes=[shape],
    )

    regions, assets = extract_bitmap_layers(
        image,
        document,
        np.zeros(image.shape[:2], dtype=np.uint8),
        BitmapExtractor.OPENCV,
        "cpu",
    )

    assert len(regions) == 1
    crop = assets[regions[0].id]
    assert crop.shape[2] == 4
    assert np.count_nonzero(crop[:, :, 3]) > 1000
    assert np.median(crop[crop[:, :, 3] > 200, :3], axis=0).tolist() == [35.0, 80.0, 150.0]
