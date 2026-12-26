import json
import subprocess
import sys

import pytest

from continuous_learning.ml.envs import orphans
from continuous_learning.ml.envs.orphans import normalize, plan, requirement_name

# name -> (requirements, optional requirements): umap needs numba, which needs llvmlite; scipy serves umap and
# a package that stays; sympy is wanted by torch, which stays.
PACKAGES = {
    "umap-learn": ({"numba", "scipy", "numpy"}, {"matplotlib"}),
    "numba": ({"llvmlite", "numpy"}, set()),
    "llvmlite": (set(), set()),
    "scipy": ({"numpy"}, set()),
    "numpy": (set(), set()),
    "matplotlib": (set(), set()),
    "torch": ({"sympy", "scipy"}, set()),
    "sympy": ({"mpmath"}, set()),
    "mpmath": (set(), set()),
    "pip": (set(), set()),
}


def test_names_are_compared_in_one_form():
    assert normalize("Segment_Anything.HQ") == "segment-anything-hq"
    assert requirement_name('umap-learn>=0.5; python_version >= "3.9"') == "umap-learn"
    assert requirement_name("  ") == ""


def test_what_only_the_extra_brought_goes_at_any_depth():
    assert plan(PACKAGES, ["umap-learn"], ["numpy", "torch"]) == ["llvmlite", "numba", "umap-learn"]


def test_what_a_staying_package_needs_stays_even_when_it_is_deep():
    assert plan(PACKAGES, ["numba", "umap-learn"], ["torch"]) == ["llvmlite", "numba", "umap-learn"]
    assert plan(PACKAGES, ["umap-learn"], []) == ["llvmlite", "numba", "umap-learn"]


def test_an_optional_requirement_of_a_staying_package_keeps_its_package():
    packages = {**PACKAGES, "torch": ({"sympy", "scipy"}, {"llvmlite"})}
    assert plan(packages, ["umap-learn"], ["numpy"]) == ["numba", "umap-learn"]


def test_a_dependency_that_stays_keeps_its_own_dependencies():
    packages = {**PACKAGES, "torch": ({"sympy", "numba"}, set())}
    assert plan(packages, ["umap-learn"], ["numpy"]) == ["scipy", "umap-learn"]  # numba and llvmlite stay


def test_pip_and_the_kept_packages_are_never_listed():
    packages = {**PACKAGES, "umap-learn": ({"pip", "numba"}, set())}
    assert "pip" not in plan(packages, ["umap-learn", "pip"], [])
    assert plan(packages, ["umap-learn"], ["numba"]) == ["umap-learn"]


def test_a_package_that_is_not_installed_is_still_asked_for():
    assert plan(PACKAGES, ["not-here"], []) == ["not-here"]


def test_the_installed_packages_are_read_with_their_requirements():
    found = orphans.installed()
    assert "pytest" in found and "pluggy" in found["pytest"][0]


def test_the_script_prints_the_list_and_refuses_missing_arguments():
    ran = subprocess.run(
        [sys.executable, "-I", orphans.__file__, "", "not-here-at-all"], capture_output=True, check=False
    )
    assert ran.returncode == 0 and json.loads(ran.stdout) == ["not-here-at-all"]
    bare = subprocess.run([sys.executable, "-I", orphans.__file__], capture_output=True, check=False)
    assert bare.returncode == 2 and orphans.main([]) == 2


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
