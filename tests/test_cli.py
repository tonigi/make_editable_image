from pathlib import Path

from editable_image.cli import build_parser, collect_inputs


def test_collect_inputs_honors_recursion(tmp_path: Path) -> None:
    (tmp_path / "one.png").write_bytes(b"")
    (tmp_path / "ignore.txt").write_text("x")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "two.webp").write_bytes(b"")

    assert collect_inputs([tmp_path], recursive=False) == [tmp_path / "one.png"]
    assert collect_inputs([tmp_path], recursive=True) == [
        nested / "two.webp",
        tmp_path / "one.png",
    ]


def test_font_embedding_is_opt_in(tmp_path: Path) -> None:
    parser = build_parser()
    default = parser.parse_args(["convert", "image.png", "--output", str(tmp_path)])
    enabled = parser.parse_args(
        ["convert", "image.png", "--output", str(tmp_path), "--embed-fonts"]
    )

    assert default.embed_fonts is False
    assert enabled.embed_fonts is True


def test_font_size_snapping_is_opt_in(tmp_path: Path) -> None:
    parser = build_parser()
    default = parser.parse_args(["convert", "image.png", "--output", str(tmp_path)])
    enabled = parser.parse_args(
        ["convert", "image.png", "--output", str(tmp_path), "--snap-font-sizes"]
    )

    assert default.snap_font_sizes is False
    assert enabled.snap_font_sizes is True


def test_shape_vectorization_is_opt_in(tmp_path: Path) -> None:
    parser = build_parser()
    default = parser.parse_args(["convert", "image.png", "--output", str(tmp_path)])
    enabled = parser.parse_args(
        [
            "convert",
            "image.png",
            "--output",
            str(tmp_path),
            "--vectorize-shapes",
            "--bitmap-extractor",
            "sam2",
        ]
    )

    assert default.vectorize_shapes is False
    assert default.bitmap_extractor == "opencv"
    assert enabled.vectorize_shapes is True
    assert enabled.bitmap_extractor == "sam2"
