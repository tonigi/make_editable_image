from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np

from .image_io import LoadedImage, load_image_path, save_png
from .bitmap_extract import extract_bitmap_layers, reconstruct_background
from .inpaint import inpaint
from .masking import build_mask
from .models import Canvas, DocumentSpec, ProcessOptions, TextRegion
from .ocr import RapidOcrEngine, snap_rotation
from .shape_recognition import detect_shapes
from .style import estimate_style, snap_sizes_to_distribution_peaks
from .svg_export import build_svg


@dataclass(slots=True)
class ProcessResult:
    image: LoadedImage
    document: DocumentSpec
    mask: np.ndarray
    background: np.ndarray
    bitmap_assets: dict[str, np.ndarray] = field(default_factory=dict)


class EditableImagePipeline:
    def __init__(self, options: ProcessOptions) -> None:
        self.options = options

    def analyze(self, image: LoadedImage, source_name: str) -> ProcessResult:
        engine = RapidOcrEngine(self.options.device)
        lines = engine.recognize(image.rgba, self.options.confidence)
        regions: list[TextRegion] = []
        for line in lines:
            estimated = estimate_style(image.rgba, line.text, line.quad)
            regions.append(
                TextRegion(
                    id=f"text-{uuid4().hex[:12]}",
                    text=line.text,
                    confidence=line.confidence,
                    source_quad=line.quad,
                    overlay_box=estimated.box,
                    rotation=snap_rotation(
                        estimated.rotation,
                        self.options.snap_angles,
                        self.options.snap_tolerance,
                    ),
                    style=estimated.style,
                )
            )
        if self.options.snap_font_sizes:
            snapped_sizes = snap_sizes_to_distribution_peaks(
                [region.style.font_size for region in regions]
            )
            for region, font_size in zip(regions, snapped_sizes, strict=True):
                region.style.font_size = font_size
        document = DocumentSpec(
            version=2 if self.options.vectorize_shapes else 1,
            source_name=source_name,
            canvas=Canvas(width=image.width, height=image.height),
            regions=regions,
        )
        if self.options.vectorize_shapes:
            text_mask = build_mask(image.rgba, document)
            document.shapes = detect_shapes(image.rgba, text_mask)
        return self.rebuild(image, document)

    def rebuild(self, image: LoadedImage, document: DocumentSpec) -> ProcessResult:
        if (document.canvas.width, document.canvas.height) != (image.width, image.height):
            raise ValueError("Document dimensions do not match the source image")
        text_only = document.model_copy(deep=True)
        text_only.shapes = []
        text_only.bitmap_regions = []
        text_mask = build_mask(image.rgba, text_only)
        bitmap_assets: dict[str, np.ndarray] = {}
        if document.shapes:
            bitmap_regions, bitmap_assets = extract_bitmap_layers(
                image.rgba,
                document,
                text_mask,
                self.options.bitmap_extractor,
                self.options.device.value,
            )
            document.bitmap_regions = bitmap_regions
        mask = build_mask(image.rgba, document)
        if document.shapes:
            background = reconstruct_background(
                image.rgba,
                document,
                mask,
                lambda source, remaining: inpaint(
                    source,
                    remaining,
                    self.options.cleanup,
                    self.options.device,
                ),
            )
        else:
            background = inpaint(image.rgba, mask, self.options.cleanup, self.options.device)
        return ProcessResult(
            image=image,
            document=document,
            mask=mask,
            background=background,
            bitmap_assets=bitmap_assets,
        )


def export_result(
    result: ProcessResult,
    directory: Path,
    stem: str,
    *,
    embed_fonts: bool = False,
) -> tuple[Path, Path, list[Path]]:
    directory.mkdir(parents=True, exist_ok=True)
    background_path = directory / f"{stem}-background.png"
    overlay_path = directory / f"{stem}-overlay.svg"
    asset_directory = directory / f"{stem}-assets"
    save_png(result.background, background_path, result.image.icc_profile)
    asset_paths: list[Path] = []
    bitmap_hrefs: dict[str, tuple[str, str]] = {}
    if result.bitmap_assets:
        asset_directory.mkdir(parents=True, exist_ok=True)
        regions = {region.id: region for region in result.document.bitmap_regions}
        for region_id, pixels in result.bitmap_assets.items():
            region = regions[region_id]
            asset_path = asset_directory / region.asset_name
            save_png(pixels, asset_path)
            asset_paths.append(asset_path)
            bitmap_hrefs[region_id] = (
                f"{asset_directory.name}/{region.asset_name}",
                asset_path.resolve().as_uri(),
            )
    overlay_path.write_text(
        build_svg(
            result.document,
            background_href=background_path.name,
            background_fallback_href=background_path.name,
            embed_fonts=embed_fonts,
            bitmap_hrefs=bitmap_hrefs,
        ),
        encoding="utf-8",
    )
    return background_path, overlay_path, asset_paths


def process_path(path: Path, options: ProcessOptions) -> ProcessResult:
    image = load_image_path(path, max_pixels=options.max_pixels)
    return EditableImagePipeline(options).analyze(image, path.name)
