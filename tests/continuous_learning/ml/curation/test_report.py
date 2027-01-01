from types import SimpleNamespace

from continuous_learning.core.storage import write_json
from continuous_learning.data.groups import save_groups
from continuous_learning.ml.curation.report import build_report, finding_flags
from continuous_learning.projects.image_records import IMAGES_FILE


def stores(tmp_path, by_image, taught, measure, hidden=(), in_progress=(), suggested=None):
    records = {key: SimpleNamespace(name=f"{key}.jpg") for key in by_image}
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
        load=lambda _: records,
        exclusions=SimpleNamespace(excluded_ids=lambda _: frozenset(hidden)),
    )
    labels = SimpleNamespace(
        roles=lambda *_: {
            **dict.fromkeys(in_progress, "in_progress"),
            **dict.fromkeys(taught, "taught"),
            **dict.fromkeys(measure, "measure"),
        },
        suggestions=lambda *_: suggested or {},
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


def test_a_frame_kept_to_measure_next_to_frames_of_its_video_that_teach_is_a_leak(tmp_path):
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": ""}
    frames = {f"f{n:02}": {**entry, "group": "video:v", "frame": n, "time": n} for n in range(20)}
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": frames})
    by_image = {key: key for key in frames}  # no near-copies: the frames are alike, not copies
    save_groups(tmp_path, "fp1", 0.95, by_image)
    images, labels, tasks = stores(tmp_path, by_image, taught=["f00"], measure=["f01"])
    data = build_report(images, labels, tasks, "p1", "classification", page=("leaks", 0, 10))
    assert data["counts"]["duplicates"] == 0 and data["counts"]["leaks"] == 1
    assert data["groups"][0]["taught"] == ["f00"] and data["groups"][0]["measure"] == ["f01"]


def test_an_unlabeled_image_with_a_suggestion_says_it_like_the_grid_of_data(tmp_path):
    by_image = {"a": "a", "b": "a"}
    save_groups(tmp_path, "fp1", 0.95, by_image)
    images, labels, tasks = stores(tmp_path, by_image, [], [], suggested={"b": ("c005", "uncertain")})
    data = build_report(images, labels, tasks, "p1", "classification", page=("duplicates", 0, 10))
    shown = {item["id"]: item["suggestion"] for item in data["groups"][0]["images"]}
    assert shown == {"a": None, "b": {"class_id": "c005", "level": "uncertain"}}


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


def test_the_answer_says_how_many_images_of_the_scope_the_groups_cover(tmp_path):
    # the groups were made while c, d and e had no embedding yet; e is excluded, d is in task 2
    save_groups(tmp_path, "fp1", 0.95, {"a": "a", "b": "a"})
    images, labels, tasks = stores(tmp_path, dict.fromkeys("abcde", "a"), [], [], hidden=["e"])
    whole = build_report(images, labels, tasks, "p1", "classification")
    assert (whole["covered"], whole["scope_images"]) == (2, 4)
    task = build_report(images, labels, tasks, "p1", "classification", task=2)
    assert (task["covered"], task["scope_images"]) == (0, 1)
