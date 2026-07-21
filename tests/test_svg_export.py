from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np

from editable_image.models import (
    BitmapRegion,
    Box,
    DocumentSpec,
    GradientStop,
    LinearGradientPaint,
    PathGeometry,
    Point,
    RectGeometry,
    ShapeRegion,
    ShapeStyle,
    SolidPaint,
)
from editable_image.pipeline import ProcessResult, export_result
from editable_image.svg_export import SVG_NS, XLINK_NS, build_svg


def test_svg_contains_linked_background_and_editable_text(document: DocumentSpec) -> None:
    svg = build_svg(
        document,
        background_href="sample #1, background.png",
        background_fallback_href="file:///tmp/sample%20%231%2C%20background.png",
    )
    root = ET.fromstring(svg)
    background = root.find(f"{{{SVG_NS}}}image")
    text_layer = root.find(f"{{{SVG_NS}}}g")
    text = root.find(f".//{{{SVG_NS}}}text")

    assert root.attrib["viewBox"] == "0 0 180 80"
    assert background is not None
    assert background.attrib == {
        "id": "cleared-background",
        "href": "sample%20%231%2C%20background.png",
        f"{{{XLINK_NS}}}href": "file:///tmp/sample%20%231%2C%20background.png",
        "x": "0",
        "y": "0",
        "width": "180",
        "height": "80",
        "preserveAspectRatio": "none",
    }
    assert text_layer is not None
    assert list(root).index(background) < list(root).index(text_layer)
    assert text is not None
    assert text.text == "A & B < C"
    assert text.attrib["font-family"] == "Lato"
    assert "@font-face" not in svg
    assert "data:font/woff2;base64," not in svg
    assert "A &amp; B &lt; C" in svg
    assert 'xmlns:xlink="http://www.w3.org/1999/xlink"' in svg


def test_svg_can_embed_used_font_faces(document: DocumentSpec) -> None:
    svg = build_svg(document, embed_fonts=True)
    assert "@font-face" in svg
    assert "data:font/woff2;base64," in svg


def test_hidden_region_is_not_exported(document: DocumentSpec) -> None:
    document.regions[0].include_overlay = False
    root = ET.fromstring(build_svg(document))
    assert root.find(f".//{{{SVG_NS}}}text") is None


def test_background_link_is_optional_for_standalone_overlay(document: DocumentSpec) -> None:
    root = ET.fromstring(build_svg(document))
    assert root.find(f"{{{SVG_NS}}}image") is None


def test_svg_contains_editable_shape_gradient_and_linked_bitmap(document: DocumentSpec) -> None:
    document.version = 2
    document.shapes = [
        ShapeRegion(
            id="panel-one",
            confidence=0.94,
            geometry=RectGeometry(box=Box(x=10, y=10, width=150, height=60), rx=8, ry=8),
            style=ShapeStyle(
                fill=LinearGradientPaint(
                    angle=90,
                    stops=[
                        GradientStop(offset=0, color="#ffffff"),
                        GradientStop(offset=1, color="#ddeeff"),
                    ],
                )
            ),
        )
    ]
    document.bitmap_regions = [
        BitmapRegion(
            id="bitmap-one",
            asset_name="bitmap-0001.png",
            box=Box(x=30, y=20, width=40, height=30),
        )
    ]
    root = ET.fromstring(
        build_svg(
            document,
            bitmap_hrefs={
                "bitmap-one": ("sample-assets/bitmap-0001.png", "file:///tmp/bitmap-0001.png")
            },
        )
    )

    gradient = root.find(f".//{{{SVG_NS}}}linearGradient")
    shape = root.find(f".//{{{SVG_NS}}}rect[@id='panel-one']")
    bitmap = root.find(f".//{{{SVG_NS}}}image[@id='bitmap-one']")
    groups = root.findall(f"{{{SVG_NS}}}g")

    assert gradient is not None
    assert shape is not None and shape.attrib["fill"] == "url(#gradient-panel-one)"
    assert bitmap is not None and bitmap.attrib["href"] == "sample-assets/bitmap-0001.png"
    assert [group.attrib["id"] for group in groups] == ["editable-content", "editable-text"]


def test_svg_renders_semantic_stroked_arrow_with_marker(document: DocumentSpec) -> None:
    document.version = 2
    document.shapes = [
        ShapeRegion(
            id="connector-arrow",
            confidence=0.93,
            geometry=PathGeometry(
                points=[Point(x=20, y=40), Point(x=150, y=40)],
                arrow_end=True,
            ),
            style=ShapeStyle(
                fill=SolidPaint(color="#555555"),
                stroke="#555555",
                stroke_width=4,
            ),
            semantic_role="arrow",
        )
    ]

    root = ET.fromstring(build_svg(document))
    marker = root.find(f".//{{{SVG_NS}}}marker[@id='editable-arrow']")
    arrow = root.find(f".//{{{SVG_NS}}}path[@id='connector-arrow']")

    assert marker is not None
    assert arrow is not None
    assert arrow.attrib["data-role"] == "arrow"
    assert arrow.attrib["fill"] == "none"
    assert arrow.attrib["marker-end"] == "url(#editable-arrow)"


def test_export_writes_linked_bitmap_assets(
    tmp_path, process_result: ProcessResult
) -> None:
    process_result.document.bitmap_regions = [
        BitmapRegion(
            id="bitmap-one",
            asset_name="bitmap-0001.png",
            box=Box(x=30, y=20, width=4, height=3),
        )
    ]
    process_result.bitmap_assets = {
        "bitmap-one": np.full((3, 4, 4), 255, dtype=np.uint8)
    }

    background, overlay, assets = export_result(process_result, tmp_path, "sample")

    assert background.exists()
    assert overlay.exists()
    assert assets == [tmp_path / "sample-assets" / "bitmap-0001.png"]
    assert assets[0].exists()
    assert "sample-assets/bitmap-0001.png" in overlay.read_text()
