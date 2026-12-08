"""Tests of anomaly.anomaly_choice."""

from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.anomaly.anomaly_choice import component_spec
from continuous_learning.ml.catalog.components import Components


def test_the_component_spec_carries_the_cached_files_of_the_extra_components():
    teacher = Components().get("efficientad")
    penalty = Components().get("imagenette")
    choice = SimpleNamespace(component=teacher, component_variant=teacher.variant("small"))
    plain = component_spec(Path("teacher.zip"), choice)
    assert (
        "extras" not in plain and plain["weights"] == str(Path("teacher.zip")) and plain["model"] == "small"
    )
    named = component_spec(Path("teacher.zip"), choice, {penalty.id: Path("penalty.tgz")})
    assert named["extras"] == {"imagenette": str(Path("penalty.tgz"))}
