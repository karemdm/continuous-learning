"""Tests of anomaly.anomaly_run."""

from types import SimpleNamespace

from continuous_learning.ml.anomaly.anomaly_run import learn_result


def test_the_result_of_a_learning_names_the_version_and_counts_the_levels():
    run = SimpleNamespace(
        number=2,
        annotation_type="anomaly",
        choice=SimpleNamespace(family=SimpleNamespace(id="ano-anomalydino")),
        support={"a": "normal", "b": "defect"},
        counts={"likely": 3},
        measured={"status": "ok"},
    )
    done = learn_result(run, {"seconds": 1.5}, 4)  # type: ignore[arg-type]
    assert done["cancelled"] is False and done["model"] == 2 and done["support"] == 2
    assert done["suggested"] == 4 and done["measure"] == {"status": "ok"} and done["seconds"] == 1.5
    assert done["levels"]["likely"] == 3 and done["levels"].get("uncertain", 0) == 0
