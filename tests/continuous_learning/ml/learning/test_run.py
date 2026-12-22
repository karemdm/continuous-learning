"""Tests of learning.run."""

from types import SimpleNamespace

from continuous_learning.ml.learning.run import learn_result


def test_the_result_of_a_learning_names_the_version_the_head_and_the_levels():
    run = SimpleNamespace(
        number=3,
        annotation_type="classification",
        family=SimpleNamespace(id="cls-memory-dinov2"),
        model=SimpleNamespace(head="knn"),
        multi=None,
        support_ids=["a", "b", "c"],
        levels={"likely": 2},
        measured={"status": "ok"},
        extractor=SimpleNamespace(fingerprint="fp"),
        started=0.0,
    )
    done = learn_result(run, {"support": {"per_class": {"x": 3}}}, 5)  # type: ignore[arg-type]
    assert done["cancelled"] is False and done["model"] == 3 and done["head"] == "knn"
    assert done["support"] == 3 and done["suggested"] == 5 and done["per_class"] == {"x": 3}
    assert done["levels"]["likely"] == 2 and done["dont_know"] == 0 and done["extractor_fp"] == "fp"
