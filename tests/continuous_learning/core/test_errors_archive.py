"""Tests of core.errors_archive."""

from continuous_learning.core.errors import message
from continuous_learning.core.errors_archive import ArchiveInvalid, ArchiveNewerFormat


def test_an_archive_error_hides_its_path_and_names_the_formats():
    invalid = ArchiveInvalid("C:/private/p.zip")
    assert invalid.public_params == {} and invalid.params["path"] == "C:/private/p.zip"
    newer = ArchiveNewerFormat(3, 2)
    assert newer.params == {"found": 3, "supported": 2}
    for lang in ("pt", "en"):
        assert "3" in message(newer.code, newer.params, lang)
