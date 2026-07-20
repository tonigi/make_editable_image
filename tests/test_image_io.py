from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from editable_image.image_io import InvalidImage, load_image_bytes


def encoded_image(format_name: str = "PNG") -> bytes:
    output = BytesIO()
    Image.new("RGBA", (12, 8), (10, 20, 30, 128)).save(output, format=format_name)
    return output.getvalue()


def test_load_png_preserves_alpha() -> None:
    loaded = load_image_bytes(encoded_image())
    assert loaded.rgba.shape == (8, 12, 4)
    assert loaded.rgba[0, 0].tolist() == [10, 20, 30, 128]


def test_rejects_unknown_and_large_decoded_images() -> None:
    with pytest.raises(InvalidImage, match="readable image"):
        load_image_bytes(b"not an image")
    with pytest.raises(InvalidImage, match="exceeds"):
        load_image_bytes(encoded_image(), max_pixels=10)

