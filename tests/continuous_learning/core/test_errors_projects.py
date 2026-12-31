"""Tests of core.errors_projects."""

from pathlib import Path

from continuous_learning.core import errors, errors_projects
from continuous_learning.core.errors_projects import DamagedFile


def test_specific_errors_use_registered_codes():
    path = Path("a.json")
    raised = [
        DamagedFile(path),
        errors_projects.UnsupportedFormatVersion(path, 3, 2),
        errors_projects.WriteFailed(path),
        errors_projects.DiskFull(path),
        errors_projects.InvalidPort("0"),
        errors_projects.InvalidLanguage("fr"),
        errors_projects.InvalidWorkspace(""),
        errors_projects.TypeChoiceNeeded("detection, segmentation"),
    ]
    assert {error.code for error in raised} <= errors.ERROR_CODES
    assert raised[1].params == {"path": str(path), "found": 3, "supported": 2}
    assert raised[5].params["allowed"] == "pt, en"


def test_an_error_with_a_path_logs_it_and_shows_none(caplog):
    with caplog.at_level("WARNING"):
        raised = DamagedFile(Path("C:/secret-folder/labels/i0001.json"))
    assert "secret-folder" in caplog.text
    assert raised.public_params == {}
    assert raised.params["path"].endswith("i0001.json")  # kept for the code that handles the error
    for lang in ("en", "pt"):
        assert "secret-folder" not in raised.translate(lang)


def test_a_damaged_label_of_a_project_names_its_file_and_not_the_folders():
    raised = DamagedFile(Path("C:/secret-folder/projects/p0001/labels/ab12.json"))
    assert raised.public_params == {"file": "labels/ab12.json"}
    assert DamagedFile(Path("C:/secret-folder/other/p0001/labels/ab12.json")).public_params == {}
