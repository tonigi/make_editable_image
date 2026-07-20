from __future__ import annotations

from xml.etree import ElementTree as ET

from editable_image.models import DocumentSpec
from editable_image.svg_export import SVG_NS, build_svg


def test_svg_contains_editable_text_and_embedded_woff2(document: DocumentSpec) -> None:
    svg = build_svg(document)
    root = ET.fromstring(svg)
    text = root.find(f".//{{{SVG_NS}}}text")

    assert root.attrib["viewBox"] == "0 0 180 80"
    assert text is not None
    assert text.text == "A & B < C"
    assert text.attrib["font-family"] == "Lato"
    assert "data:font/woff2;base64," in svg
    assert "A &amp; B &lt; C" in svg


def test_hidden_region_is_not_exported(document: DocumentSpec) -> None:
    document.regions[0].include_overlay = False
    root = ET.fromstring(build_svg(document))
    assert root.find(f".//{{{SVG_NS}}}text") is None

