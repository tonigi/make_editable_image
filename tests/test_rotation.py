import pytest

from editable_image.cli import parse_angles
from editable_image.ocr import angular_distance, snap_rotation


DEFAULTS = [0, 45, 90, -45, -90]


@pytest.mark.parametrize(
    ("detected", "expected"),
    [(3.5, 0), (41, 45), (94.5, 90), (-42, -45), (-86, -90)],
)
def test_rotation_snaps_to_default_targets(detected: float, expected: float) -> None:
    assert snap_rotation(detected, DEFAULTS, tolerance=6) == expected


def test_rotation_outside_tolerance_is_preserved() -> None:
    assert snap_rotation(18, DEFAULTS, tolerance=6) == 18


def test_rotation_distance_wraps_at_180_degrees() -> None:
    assert angular_distance(179, -179) == 2


def test_parse_custom_angles() -> None:
    assert parse_angles("0, 30, -30, 90") == [0, 30, -30, 90]
    with pytest.raises(Exception, match="between -180 and 180"):
        parse_angles("0,270")
