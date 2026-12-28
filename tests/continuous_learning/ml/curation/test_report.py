from types import SimpleNamespace

from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation.report import build_report, finding_flags


def stores(tmp_path, by_image, taught, measure, hidden=(), in_progress=()):
    records = {key: SimpleNamespace(name=f"{key}.jpg") for key in by_image}
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
        load=lambda _: records,
        exclusions=SimpleNamespace(excluded_ids=lambda _: frozenset(hidden)),
    )
    labels = SimpleNamespace(
        reference_ids=lambda *_: set(measure),
        labeled_ids=lambda *_: set(taught) | set(measure),
        revisions=lambda *_, started=False: dict.fromkeys([*taught, *measure, *in_progress], 1),
    )
    tasks = SimpleNamespace(membership=lambda _: {key: 2 if key == "d" else 1 for key in by_image})
    return images, labels, tasks


def test_without_groups_nothing_is_ready(tmp_path):
    images, labels, tasks = stores(tmp_path, {"a": "a"}, [], [])
    data = build_report(images, labels, tasks, "p1", "classification")
    assert data["ready"] is False and data["counts"] == {"duplicates": 0, "similar": 0, "leaks": 0}


def test_roles_leaks_and_exclusions_are_read_from_the_current_state(tmp_path):
    by_image = {"a": "a", "b": "a", "c": "a", "e": "a", "d": "d"}
    save_groups(tmp_path, "fp1", 0.95, by_image)
    images, labels, tasks = stores(tmp_path, by_image, taught=["a"], measure=["b"], in_progress=["e"])
    data = build_report(images, labels, tasks, "p1", "classification", page=("duplicates", 0, 10))
    assert data["ready"] and data["counts"] == {"duplicates": 1, "similar": 0, "leaks": 1}
    roles = {item["id"]: item["role"] for item in data["groups"][0]["images"]}
    assert roles == {"a": "taught", "b": "measure", "c": "unlabeled", "e": "in_progress"}
    leaks = build_report(images, labels, tasks, "p1", "classification", page=("leaks", 0, 10))["groups"]
    assert leaks[0]["taught"] == ["a"] and leaks[0]["measure"] == ["b"]
    assert finding_flags(images, labels, tasks, "p1", "classification", ["c", "d"]) == {
        "c": ["leak", "duplicate"]
    }
    images, labels, tasks = stores(tmp_path, by_image, taught=["a"], measure=["b"], hidden=["b"])
    assert build_report(images, labels, tasks, "p1", "classification")["counts"]["leaks"] == 0


def test_the_groups_are_counted_in_the_scope_and_listed_a_page_at_a_time(tmp_path):
    by_image = {"a": "a", "b": "a", "d": "d", "e": "d", "f": "f", "g": "f"}
    save_groups(tmp_path, "fp1", 0.95, by_image)
    images, labels, tasks = stores(tmp_path, by_image, taught=[], measure=[])
    whole = build_report(images, labels, tasks, "p1", "classification", page=("duplicates", 1, 1))
    assert whole["counts"]["duplicates"] == 3 and whole["images"]["duplicates"] == 6
    assert [group["id"] for group in whole["groups"]] == ["d"] and whole["groups_total"] == 3
    scoped = build_report(images, labels, tasks, "p1", "classification", task=2, page=("duplicates", 0, 10))
    assert scoped["counts"]["duplicates"] == 1 and [group["id"] for group in scoped["groups"]] == ["d"]
    assert build_report(images, labels, tasks, "p1", "classification")["groups"] == []
