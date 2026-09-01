from pathlib import Path
import sys

import pytest


gradio = pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import make_bundle, parse_snap_angles, safe_stem  # noqa: E402


def test_parse_snap_angles() -> None:
    assert parse_snap_angles("0, 45, -90") == [0.0, 45.0, -90.0]

    with pytest.raises(ValueError, match="between -180 and 180"):
        parse_snap_angles("181")


def test_safe_stem() -> None:
    assert safe_stem(Path("A diagram (final).png")) == "A-diagram-final"
    assert safe_stem(Path("....png")) == "image"


def test_bundle_keeps_output_directory(tmp_path: Path) -> None:
    output = tmp_path / "sample"
    assets = output / "sample-assets"
    assets.mkdir(parents=True)
    (output / "sample-overlay.svg").write_text("<svg/>", encoding="utf-8")
    (assets / "bitmap.png").write_bytes(b"png")

    bundle_path = make_bundle(output, "sample")

    import zipfile

    with zipfile.ZipFile(bundle_path) as bundle:
        assert bundle.namelist() == [
            "sample/sample-assets/bitmap.png",
            "sample/sample-overlay.svg",
        ]
