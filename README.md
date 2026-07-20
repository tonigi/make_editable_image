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

SVGs reference font family names by default to keep files small. Add `--embed-fonts` to embed the used WOFF2 font faces for portable rendering.

## Notes

- The default OpenCV cleanup is fast and works best on flat or slowly varying backgrounds.
- LaMa can improve larger removals over textured backgrounds but adds PyTorch and a much larger model.
- Font recovery is approximate. The app bundles OFL-licensed Lato and Liberation faces; embedding them is optional.
- The script accepts PNG, JPEG, and WebP images up to 50 MB and 40 megapixels.
