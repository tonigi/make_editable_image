from __future__ import annotations

from xml.etree import ElementTree as ET

from editable_image.models import DocumentSpec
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
