from pathlib import Path

from continuous_learning.ml.learning.likely import likely_calibration
from continuous_learning.ml.versions.models import write_card


def _card(levels: dict) -> dict:
    return {"levels": levels}


def test_no_version_gives_none(tmp_path: Path) -> None:
    assert likely_calibration(tmp_path, None) is None


def test_a_missing_card_gives_none(tmp_path: Path) -> None:
    assert likely_calibration(tmp_path, 3) is None


def test_a_card_without_calibration_gives_none(tmp_path: Path) -> None:
    write_card(tmp_path, 1, _card({}))
    assert likely_calibration(tmp_path, 1) is None


def test_the_status_and_what_is_missing_come_from_the_card(tmp_path: Path) -> None:
    write_card(tmp_path, 1, _card({"likely": {"status": "unreachable", "more_images": 7, "images_left": 3}}))
    assert likely_calibration(tmp_path, 1) == {"status": "unreachable", "more_images": 7, "images_left": 3}


def test_what_the_card_does_not_say_is_none(tmp_path: Path) -> None:
    write_card(tmp_path, 1, _card({"likely": {"status": "calibrated", "more_images": "x"}}))
    assert likely_calibration(tmp_path, 1) == {
        "status": "calibrated",
        "more_images": None,
        "images_left": None,
    }
