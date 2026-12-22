import tomllib
from pathlib import Path

import pytest

from continuous_learning.ml.catalog import extras
from continuous_learning.ml.catalog.extras import (
    CORE_REQUIREMENTS,
    EXTRA_REQUIREMENTS,
    EXTRA_SOURCES,
    PACKAGE_LICENCES,
    STANDALONE_EXTRAS,
    extra_licences,
    extra_requirements,
    protected_packages,
    removable_packages,
    requirement_name,
    sharing_extras,
    standalone_modules,
)

PYPROJECT = Path(__file__).parents[4] / "pyproject.toml"
NOT_INSTALLABLE = {"dev", "e2e"}  # for contributors, never installed from the interface


def pyproject():
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def pyproject_extras():
    return pyproject()["optional-dependencies"]


def test_the_table_and_pyproject_list_the_same_extras_and_requirements():
    declared = {
        name: tuple(lines) for name, lines in pyproject_extras().items() if name not in NOT_INSTALLABLE
    }
    assert declared == EXTRA_REQUIREMENTS


def test_every_extra_pins_a_minimum_and_the_vcs_requirement_pins_a_commit():
    for extra, lines in EXTRA_REQUIREMENTS.items():
        assert lines, extra
        for line in lines:
            assert ">=" in line or "@" in line, line
            if "git+" in line:
                assert len(line.rsplit("@", 1)[1]) == 40, line


def test_an_unknown_extra_has_no_requirements():
    assert extra_requirements("nope") == []


def test_the_core_table_and_pyproject_list_the_same_requirements():
    assert tuple(pyproject()["dependencies"]) == CORE_REQUIREMENTS


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("torch>=2.8,<2.16", "torch"),
        ("hydra-core>=1.3.2", "hydra-core"),
        ("SAM-2 @ git+https://github.com/facebookresearch/sam2@abc", "sam-2"),
        ("python_multipart.x>=1", "python-multipart-x"),
        ("", ""),
    ],
)
def test_the_name_of_a_requirement_is_normalized(line, name):
    assert requirement_name(line) == name


def test_removing_ml_while_sam_stays_keeps_torch():
    assert removable_packages("ml", ["ml", "sam"]) == []
    assert removable_packages("sam", ["ml", "sam"]) == ["hydra-core", "iopath", "sam-2"]


def test_removing_the_last_extra_that_needs_torch_removes_it():
    assert removable_packages("ml", ["ml", "onnx"]) == ["timm", "torch"]
    assert "torch" in removable_packages("sam", ["sam"])


def test_core_packages_and_the_application_are_never_removable(monkeypatch):
    table = {**EXTRA_REQUIREMENTS, "odd": ("numpy>=1", "Pillow>=10", "continuous_learning>=0", "rich>=1")}
    monkeypatch.setattr(extras, "EXTRA_REQUIREMENTS", table)
    assert removable_packages("odd", []) == ["rich"]
    assert {"numpy", "pillow", "psutil", "continuous-learning"} <= protected_packages()
    for extra in EXTRA_REQUIREMENTS:
        assert not set(removable_packages(extra, [])) & protected_packages()


def test_the_extras_that_share_a_package_are_named_without_the_core():
    assert sharing_extras("ml", ["ml", "mobilesam", "onnx"]) == ["mobilesam"]
    assert sharing_extras("onnx", ["ml", "sam"]) == []
    assert sharing_extras("nope", ["ml"]) == []


def test_an_unknown_extra_removes_nothing():
    assert removable_packages("nope", ["ml"]) == []


def test_a_standalone_extra_has_requirements_and_the_probe_looks_for_its_module():
    assert STANDALONE_EXTRAS["umap"].extra == "umap"
    assert extra_requirements("umap") == ["umap-learn>=0.5", "scikit-learn>=1.5"]
    assert standalone_modules() == ["umap", "sklearn", "onnx", "onnxruntime"]  # sklearn: HDBSCAN and Ward


def test_every_package_of_an_extra_has_a_licence_and_every_extra_a_source():
    for extra, lines in EXTRA_REQUIREMENTS.items():
        assert {requirement_name(line) for line in lines} <= set(PACKAGE_LICENCES), extra
        assert EXTRA_SOURCES[extra].startswith("https://"), extra
    assert extra_licences("ml") == ["Apache-2.0", "BSD-3-Clause"]
    assert extra_licences("nope") == []
