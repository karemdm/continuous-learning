import tomllib
from pathlib import Path

from continuous_learning.ml.extras import EXTRA_REQUIREMENTS, extra_requirements

PYPROJECT = Path(__file__).parents[3] / "pyproject.toml"
NOT_INSTALLABLE = {"dev"}  # for contributors, never installed from the interface


def pyproject_extras():
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return data["project"]["optional-dependencies"]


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
