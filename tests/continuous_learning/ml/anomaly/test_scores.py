"""Tests of anomaly.scores."""

from types import SimpleNamespace

from tests.continuous_learning.ml.anomaly.conftest import TYPE, populate, reject

from continuous_learning.ml.anomaly.anomaly import Levels, Threshold
from continuous_learning.ml.anomaly.scores import (
    bank_ids,
    defect_class_of,
    guess_of,
    keep_maps,
    kept_ids,
    measure_anomaly,
    measure_kept,
    share,
)
from continuous_learning.ml.versions.models import list_cards, version_dir


def test_share_gives_a_wilson_interval_around_the_share():
    found = share(8, 10)
    assert found["value"] == 0.8 and found["low"] < 0.8 < found["high"] and found["n"] == 10
    assert share(0, 0)["value"] is None
    none, every = share(0, 14), share(14, 14)
    assert str(none["low"]) == "0.0" and str(every["high"]) == "1.0"  # never -0.0 nor past 1


def test_measure_anomaly_adds_the_shares_at_the_threshold():
    scores = [0.1] * 10 + [0.9] * 9 + [0.05]
    abnormal = [False] * 10 + [True] * 10
    measured = measure_anomaly(scores, abnormal, [str(index) for index in range(20)], 0.5)
    shares = measured["at_threshold"]
    assert (shares["defects_found"]["hits"], shares["defects_found"]["n"]) == (9, 10)
    assert shares["normal_flagged"]["hits"] == 0
    assert "at_threshold" not in measure_anomaly(scores, abnormal, ["g"] * 20, None)
    assert "at_threshold" not in measure_anomaly(scores[:5], abnormal[:5], ["g"] * 5, 0.5)


def levels_for(likely_abnormal=0.8, likely_normal=0.2):
    return Levels(Threshold(0.5, 0.3, 10), likely_abnormal, likely_normal, {}, {}, None, None)


def test_guess_of_gives_the_side_the_level_and_the_other_side_to_fall_back_on():
    abnormal = guess_of(0.9, levels_for(), "n", ("d", True), 2, "j1")
    assert (abnormal["class"], abnormal["level"], abnormal["model"]) == ("d", "likely", 2)
    assert [item["class"] for item in abnormal["top"]] == ["d", "n"]
    assert guess_of(0.9, levels_for(), "n", ("d", False), 2, "j1")["level"] == "uncertain"
    normal = guess_of(0.1, levels_for(), "n", ("d", True), 2, "j1")
    assert (normal["class"], normal["level"]) == ("n", "likely")
    assert [item["class"] for item in normal["top"]] == ["n", "d"]
    assert guess_of(0.4, levels_for(), "n", ("d", True), 2, "j1")["level"] == "uncertain"


def test_defect_class_of_one_class_several_and_nearest():
    assert defect_class_of("i", ["d1"], {}) == ("d1", True)
    assert defect_class_of("i", ["d1", "d2"], {}) == ("d1", False)
    assert defect_class_of("i", ["d1", "d2"], {"i": "d2"}) == ("d2", False)


def test_a_rejection_never_enters_the_bank(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["support"] == first["support"] and second["bank"] == first["bank"]
    banked = bank_ids(version_dir(kit.project_dir, second["number"]))
    assert sorted(banked) == sorted(made["normal"])  # only the images a person labelled Normal


def kept_entry(reference):
    return SimpleNamespace(in_evaluation=True, reference=reference)


def test_kept_ids_lists_the_scored_images_kept_to_measure_in_the_order_to_do():
    entries = {"a": kept_entry("n"), "b": None, "c": kept_entry("d"), "d": kept_entry("n")}
    assert kept_ids(entries, ["d", "b", "c", "a"], {"a": 0.1, "b": 0.2, "d": 0.3}) == ["d", "a"]


def test_measure_kept_counts_the_images_kept_to_measure_the_worker_could_not_read():
    entries = {f"n{i}": kept_entry("normal") for i in range(4)} | {f"d{i}": kept_entry("x") for i in range(4)}
    scores = {f"n{i}": 0.1 * i for i in range(4)} | {f"d{i}": 0.9 for i in range(3)}
    ids = kept_ids(entries, list(entries), scores)
    measured = measure_kept(entries, ids, scores, "normal", {}, 0.5)
    assert measured["without_score"] == 1


def test_keep_maps_copies_only_the_maps_of_the_images_given(tmp_path):
    out, target = tmp_path / "out", tmp_path / "version"
    (out / "anomaly").mkdir(parents=True)
    target.mkdir()
    for image_id in ("a", "b"):
        (out / "anomaly" / f"{image_id}.npy").write_bytes(b"x")
    keep_maps(out, target, ["a", "missing"])
    assert sorted(path.name for path in (target / "maps").iterdir()) == ["a.npy"]
