# Editable Image

Editable Image is a local Python script that removes printed text from bitmap images and reconstructs it as a portable, editable SVG text layer. It uses compact PP-OCRv6 models through RapidOCR.

## Install

Python 3.11 or newer and `uv` are recommended.

```bash
uv sync --extra cpu --extra test
uv run python make_editable_image.py models install ocr
```

For NVIDIA OCR acceleration, use `--extra cuda` instead of `--extra cpu`. Add `--extra lama` to install optional neural inpainting support. LaMa's approximately 200 MB model is only downloaded by an explicit command:

```bash
uv run python make_editable_image.py models install lama
```

## Use

```bash
uv run python make_editable_image.py image.png --output output
uv run python make_editable_image.py images/ --recursive --output output
```

Each input produces `<output>/<image-name>/<image-name>-background.png` and `<image-name>-overlay.svg`. The SVG links the sibling background PNG, so keep both files together when moving the output. Run `uv run python make_editable_image.py --help` for all options. The installed `editable-image convert ...` command is equivalent.

Detected text orientation snaps to `0`, `45`, `90`, `-45`, or `-90` degrees when it is within 6 degrees of a target. Override this with `--snap-angles 0,30,60,90,-30,-60,-90` and `--snap-tolerance 4`.

Add `--snap-font-sizes` to estimate the font-size distribution across each image and snap nearby estimates to its supported peaks. Isolated sizes, such as a single large heading, remain unchanged.

SVGs reference font family names by default to keep files small. Add `--embed-fonts` to embed the used WOFF2 font faces for portable rendering.

## Notes

- The default OpenCV cleanup is fast and works best on flat or slowly varying backgrounds.
- LaMa can improve larger removals over textured backgrounds but adds PyTorch and a much larger model.
- Font recovery is approximate. The app bundles OFL-licensed Lato and Liberation faces; embedding them is optional.
- The script accepts PNG, JPEG, and WebP images up to 50 MB and 40 megapixels.

# Method

The conversion is a hybrid OCR and image-processing pipeline. It does not use a large generative model for the normal workflow.

1. **Decode the bitmap.** Pillow reads PNG, JPEG, or WebP input, applies EXIF orientation, preserves the ICC profile, and converts the pixels to an RGBA NumPy array.
2. **Detect and recognize text.** RapidOCR runs the compact PP-OCRv6-small detection and recognition models through ONNX Runtime. ONNX Runtime provides either CPU execution or optional NVIDIA CUDA acceleration. The OCR result supplies the text, confidence, and four-corner polygon for each line.
3. **Estimate text appearance.** OpenCV measures the line angle and foreground color from pixels inside each OCR polygon. Pillow renders candidates from the bundled Lato faces, and OpenCV compares their masks with the source to estimate regular or bold weight, italic style, and font size. With `--snap-font-sizes`, NumPy evaluates a Gaussian kernel density over all estimated sizes, keeps peaks supported by multiple lines, and snaps nearby sizes to those peaks. This is an approximation rather than recovery of the original font file.
4. **Normalize orientation.** The measured line angle is snapped to a configured target when it falls within the snap tolerance. The default targets are `0`, `45`, `90`, `-45`, and `-90` degrees.
5. **Build the removal mask.** OpenCV compares each text region with its local border color in LAB color space, filters connected components, and expands the result slightly so antialiased character edges are included.
6. **Reconstruct the background.** By default, OpenCV's Telea inpainting fills the masked pixels. With `--cleanup lama`, the optional LaMa model runs through PyTorch and usually handles larger or textured regions better.
7. **Write the two outputs.** Pillow saves the cleared bitmap as PNG. Python's XML library writes an SVG containing a linked `<image>` background followed by editable `<text>` elements with the estimated position, rotation, color, size, weight, and style. With `--embed-fonts`, FontTools converts the used bundled faces to WOFF2 and stores them inside the SVG; otherwise the SVG only names the fonts.
