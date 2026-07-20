from pathlib import Path

from editable_image.cli import collect_inputs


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

