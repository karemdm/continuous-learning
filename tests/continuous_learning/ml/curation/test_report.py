from types import SimpleNamespace

from continuous_learning.ml.core.groups import save_groups
from continuous_learning.ml.curation.report import build_report


def stores(tmp_path, by_image, taught, measure, hidden=()):
    records = {key: SimpleNamespace(name=f"{key}.jpg") for key in by_image}
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
        load=lambda _: records,
        exclusions=SimpleNamespace(excluded_ids=lambda _: frozenset(hidden)),
    )
    labels = SimpleNamespace(
        reference_ids=lambda *_: set(measure), labeled_ids=lambda *_: set(taught) | set(measure)
    )
    tasks = SimpleNamespace(membership=lambda _: dict.fromkeys(by_image, 1))
    return images, labels, tasks


def test_without_groups_nothing_is_ready(tmp_path):
    images, labels, tasks = stores(tmp_path, {"a": "a"}, [], [])
    data = build_report(images, labels, tasks, "p1", "classification")
    assert data["ready"] is False and data["counts"] == {"duplicates": 0, "similar": 0, "leaks": 0}


def test_roles_leaks_and_exclusions_are_read_from_the_current_state(tmp_path):
    by_image = {"a": "a", "b": "a", "c": "a", "d": "d"}
    save_groups(tmp_path, "fp1", 0.95, by_image)
    images, labels, tasks = stores(tmp_path, by_image, taught=["a"], measure=["b"])
    data = build_report(images, labels, tasks, "p1", "classification")
    assert data["ready"] and data["counts"] == {"duplicates": 1, "similar": 0, "leaks": 1}
    roles = {item["id"]: item["role"] for item in data["duplicates"][0]["images"]}
    assert roles == {"a": "taught", "b": "measure", "c": "unlabeled"}
    assert data["leaks"][0]["taught"] == ["a"] and data["leaks"][0]["measure"] == ["b"]
    images, labels, tasks = stores(tmp_path, by_image, taught=["a"], measure=["b"], hidden=["b"])
    assert build_report(images, labels, tasks, "p1", "classification")["counts"]["leaks"] == 0
