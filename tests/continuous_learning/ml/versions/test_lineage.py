"""Tests of ml.versions.lineage."""

import subprocess
import sys
from pathlib import Path

from continuous_learning import __version__
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.versions.lineage import package_versions, version_lineage, weights_of


def test_the_packages_are_read_from_the_python_and_a_missing_one_is_left_out():
    found = package_versions(sys.executable, ["pytest", "no-such-package-here"])
    assert list(found) == ["pytest"] and found["pytest"]


def test_a_python_that_does_not_answer_gives_no_packages(tmp_path: Path):
    assert package_versions(tmp_path / "missing-python") == {}


def test_a_python_that_answers_something_other_than_a_map_gives_no_packages(tmp_path: Path, monkeypatch):
    def answer(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=b"[1, 2]\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", answer)
    assert package_versions(tmp_path / "python") == {}


def test_the_lineage_names_the_app_version_and_the_pinned_weights():
    catalogue = Components()
    parts = [
        (component, variant) for component in catalogue.components.values() for variant in component.variants
    ][:3]
    pinned = [part for part in parts if part[1].weights is not None]
    lineage = version_lineage(None, parts)
    assert lineage["app_version"] == __version__ and lineage["packages"] == {}
    assert len(lineage["weights"]) == len(pinned)
    for entry, (component, variant) in zip(weights_of(pinned), pinned, strict=True):
        assert entry["component"] == component.id and entry["variant"] == variant.id
        assert entry["revision"] == variant.weights.revision and entry["sha256"] == variant.weights.sha256
