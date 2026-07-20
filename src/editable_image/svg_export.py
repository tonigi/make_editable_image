from __future__ import annotations

from urllib.parse import quote
from xml.etree import ElementTree as ET

from .fonts import font_data_uri, get_face
from .models import DocumentSpec, TextRegion


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


def build_svg(
    document: DocumentSpec,
    background_href: str | None = None,
    background_fallback_href: str | None = None,
    embed_fonts: bool = False,
) -> str:
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": str(document.canvas.width),
            "height": str(document.canvas.height),
            "viewBox": f"0 0 {document.canvas.width} {document.canvas.height}",
            "version": "1.1",
        },
    )
    if embed_fonts:
        used = {
            (region.style.font_family, region.style.font_weight, region.style.italic)
            for region in document.regions
            if region.include_overlay and region.text
        }
        definitions = ET.SubElement(root, f"{{{SVG_NS}}}defs")
        style = ET.SubElement(definitions, f"{{{SVG_NS}}}style", {"type": "text/css"})
        style.text = "\n" + "\n".join(font_rule(*item) for item in sorted(used)) + "\n"

    if background_href:
        relative_href = quote(background_href, safe="/:%-._~")
        fallback_href = quote(
            background_fallback_href or background_href,
            safe="/:%-._~",
        )
        ET.SubElement(
            root,
            f"{{{SVG_NS}}}image",
            {
                "id": "cleared-background",
                "href": relative_href,
                f"{{{XLINK_NS}}}href": fallback_href,
                "x": "0",
                "y": "0",
                "width": str(document.canvas.width),
                "height": str(document.canvas.height),
                "preserveAspectRatio": "none",
            },
        )

    layer = ET.SubElement(root, f"{{{SVG_NS}}}g", {"id": "editable-text"})
    for region in document.regions:
        if region.include_overlay and region.text:
            layer.append(text_element(region))
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def font_rule(family: str, weight: int, italic: bool) -> str:
    face = get_face(family, weight, italic)
    style = "italic" if italic else "normal"
    return (
        f"@font-face {{font-family:'{face.family}';font-style:{style};"
        f"font-weight:{face.weight};src:url('{font_data_uri(face.filename)}') format('woff2');}}"
    )


def text_element(region: TextRegion) -> ET.Element:
    box = region.overlay_box
    style = region.style
    anchor_x = {
        "start": box.x,
        "middle": box.x + box.width / 2,
        "end": box.x + box.width,
    }[style.anchor]
    baseline = box.y + box.height * 0.82
    attributes = {
        "id": region.id,
        "x": compact(anchor_x),
        "y": compact(baseline),
        "font-family": style.font_family,
        "font-size": compact(style.font_size),
        "font-weight": str(style.font_weight),
        "font-style": "italic" if style.italic else "normal",
        "fill": style.fill,
        "fill-opacity": compact(style.opacity),
        "stroke": style.stroke,
        "stroke-width": compact(style.stroke_width),
        "letter-spacing": compact(style.letter_spacing),
        "text-anchor": style.anchor,
        "data-confidence": compact(region.confidence),
        "data-source-quad": " ".join(f"{compact(p.x)},{compact(p.y)}" for p in region.source_quad),
    }
    if abs(region.rotation) > 0.01:
        attributes["transform"] = f"rotate({compact(region.rotation)} {compact(anchor_x)} {compact(baseline)})"
    element = ET.Element(f"{{{SVG_NS}}}text", attributes)
    element.text = region.text
    return element


def compact(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")
