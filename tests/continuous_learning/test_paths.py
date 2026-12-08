"""The folders of the package are computed in one place and exist next to it."""

from pathlib import Path

import continuous_learning
from continuous_learning import paths


def test_package_dir_is_the_folder_of_the_package() -> None:
    assert Path(continuous_learning.__file__).resolve().parent == paths.PACKAGE_DIR


def test_data_folders_exist_below_the_package() -> None:
    for folder in (paths.WORKERS_DIR, paths.FAMILIES_DIR, paths.COMPONENTS_DIR, paths.EXAMPLES_DIR):
        assert folder.is_dir()
        assert folder.is_relative_to(paths.ML_DIR)
    assert paths.ML_DIR.parent == paths.PACKAGE_DIR
    assert (paths.WEB_DIR / "templates").is_dir()
    assert (paths.WEB_DIR / "static").is_dir()
