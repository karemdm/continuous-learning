import threading
from functools import partial

import pytest

from continuous_learning import labeled_import as module
from continuous_learning.classes import Classes
from continuous_learning.errors import ClassNotFound, NameEmpty
from continuous_learning.images import Candidate, Images, check_folder
from continuous_learning.labeled_folder import FILE, ROOT, scan_folder
from continuous_learning.labeled_import import (
    EXISTING,
    IGNORE,
    NEW,
    UNLABELED,
    ClassChoice,
    Scan,
    build_plan,
    build_preview,
    match_class,
    normalize_name,
    resolve_choices,
    shared_prefix,
    strip_prefix,
    submit_import_labeled,
)
from continuous_learning.labels import Labels
from continuous_learning.projects import Projects
from continuous_learning.scheduler import Scheduler
from continuous_learning.workspace import Workspace

WAIT = 20


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def stack(workspace):
    projects = Projects(workspace)
    images = Images(projects)
    labels = Labels(projects, images)
    images.add_removal_listener(labels.discard)
    classes = Classes(projects, labels.count_class)
    scheduler = Scheduler(workspace)
    scheduler.start()
    yield projects, images, labels, classes, scheduler
    scheduler.shutdown()


@pytest.fixture
def pid(stack):
    return stack[0].create("Tiles").id


def class_names(stack, pid):
    return [item.name for item in stack[0].get(pid).classes]


def run(stack, pid, scan, choices, replace=False, detect_masks=True):
    projects, images, labels, classes, scheduler = stack
    job = submit_import_labeled(
        scheduler, images, labels, classes, pid, scan, choices, replace, detect_masks, {"source": "folder"}
    )
    return scheduler.wait(job.id, WAIT)


def label_names(stack, pid):
    """(class name, source, via) by image file name, for the labelled images."""
    projects, images, labels, classes, scheduler = stack
    names = {item.id: item.name for item in projects.get(pid).classes}
    found = {}
    for image_id, record in images.load(pid).items():
        label = labels.get(pid, image_id).class_label
        if label is not None:
            found[record.name] = (names[label.class_id], label.source, label.via)
    return found


def test_normalize_ignores_case_accents_and_spaces():
    assert normalize_name("  Sem   Defeitô ") == "sem defeito" == normalize_name("SEM DEFEITO")


def test_shared_prefix_is_found_only_at_a_separator_and_when_something_is_left():
    assert shared_prefix(["MT_Crack", "MT_Free", "mt_Fray"]) == "MT_"
    assert shared_prefix(["class-1", "class-2"]) == "class-"
    assert shared_prefix(["Crack", "Free"]) is None
    assert shared_prefix(["MT_Crack"]) is None
    assert shared_prefix(["MT_", "MT_Free"]) is None  # one name would be empty
    assert shared_prefix(["cats", "cars"]) is None  # the common letters do not end at a separator


def test_strip_prefix_only_when_the_name_starts_with_it():
    assert strip_prefix("MT_Crack", "MT_") == "Crack" and strip_prefix("mt_crack", "MT_") == "crack"
    assert strip_prefix("Other", "MT_") == "Other" and strip_prefix("MT_", "MT_") == "MT_"
    assert strip_prefix("MT_Crack", None) == "MT_Crack"


def test_match_class_ignores_case_and_accents(stack, pid):
    projects, _, _, classes, _ = stack
    classes.add(pid, "Irregular")
    classes_of = projects.get(pid).classes
    assert match_class(classes_of, "IRREGULÁR").name == "Irregular"
    assert match_class(classes_of, "nothing", "irregular").name == "Irregular"
    assert match_class(classes_of, "nothing") is None


def test_preview_counts_images_and_masks_and_suggests_without_applying_the_prefix(
    stack, pid, tmp_path, dataset
):
    _, _, _, classes, _ = stack
    classes.add(pid, "MT_Crack")
    classes.add(pid, "Free")
    root = dataset.build(
        tmp_path / "mt", {"MT_Crack": 2, "MT_Free": 3, "MT_Fray": 1}, inner=("Imgs",), masks=True
    )
    (root / "dataset.jpg").write_bytes(b"x")
    found = scan_folder(check_folder(str(root)), FILE, 2)
    project_classes = stack[0].get(pid).classes
    preview = build_preview(found.scan, project_classes, True)
    by_name = {group.name: group for group in preview.groups}
    assert [(g.name, g.images, g.masks) for g in preview.groups] == [
        ("MT_Crack", 2, 2),
        ("MT_Fray", 1, 1),
        ("MT_Free", 3, 3),
    ]
    assert preview.total_images == 6 and preview.total_masks == 6 and preview.unclassified == 1
    assert preview.prefix == "MT_" and preview.strip_prefix is False
    assert by_name["MT_Crack"].suggestion.action == EXISTING and by_name["MT_Crack"].label == "MT_Crack"
    assert by_name["MT_Free"].suggestion.action == NEW and by_name["MT_Free"].suggestion.name == "MT_Free"
    assert by_name["MT_Free"].example.endswith(".jpg")
    stripped = build_preview(found.scan, project_classes, True, use_prefix=True)
    names = {group.name: group for group in stripped.groups}
    assert stripped.strip_prefix is True
    assert names["MT_Free"].suggestion.action == EXISTING and names["MT_Free"].label == "Free"
    assert names["MT_Fray"].suggestion.name == "Fray"
    assert names["MT_Crack"].suggestion.action == EXISTING  # the whole name still matches


def test_a_file_near_the_root_is_counted_as_without_class(tmp_path, dataset, make_image):
    root = dataset.build(tmp_path / "ds", {"A": 1, "B": 1})
    make_image(root / "loose.jpg", seed=3)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    preview = build_preview(found.scan, [], True)
    assert preview.unclassified == 1 and preview.total_images == 2 and preview.ignored == 0


def test_preview_without_mask_detection_counts_the_pngs_as_images(tmp_path, dataset):
    root = dataset.build(tmp_path / "mt", {"A": 2, "B": 1}, masks=True)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    preview = build_preview(found.scan, [], False)
    assert preview.total_images == 6 and preview.total_masks == 0 and preview.prefix is None


def test_resolve_creates_new_classes_once_and_reuses_existing_names(stack, pid):
    _, _, _, classes, _ = stack
    kept = classes.add(pid, "Crack")
    choices = [
        ClassChoice("MT_Crack", EXISTING, class_id=kept.id),
        ClassChoice("MT_Free", NEW, new_name="Sem defeito"),
        ClassChoice("Free", NEW, new_name="sem defeito"),  # same class, other case
        ClassChoice("Other", NEW, new_name="crack"),  # an existing name: no new class
        ClassChoice("Skip me", IGNORE),
        ClassChoice("Plain", NEW),  # the name found
    ]
    resolved = resolve_choices(classes, pid, choices)
    assert resolved.created == ("Sem defeito", "Plain")
    free = resolved.by_name["mt_free"]
    assert resolved.by_name["free"] == free and resolved.by_name["other"] == kept.id
    assert resolved.by_name["skip me"] is None and resolved.by_name["mt_crack"] == kept.id
    assert class_names(stack, pid) == ["Crack", "Sem defeito", "Plain"]


def test_a_bad_choice_creates_nothing(stack, pid):
    _, _, _, classes, _ = stack
    with pytest.raises(ClassNotFound):
        resolve_choices(classes, pid, [ClassChoice("A", NEW), ClassChoice("B", EXISTING, class_id="c999")])
    with pytest.raises(ClassNotFound):
        resolve_choices(classes, pid, [ClassChoice("A", EXISTING)])
    with pytest.raises(NameEmpty):
        resolve_choices(classes, pid, [ClassChoice("A", NEW), ClassChoice("B", NEW, new_name="  ")])
    assert class_names(stack, pid) == []


def test_build_plan_skips_files_without_a_class_or_with_an_ignored_name(stack, pid, tmp_path):
    scan = Scan(
        [Candidate(tmp_path / n, n, "g") for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg")],
        ["A", "B", None, "Unknown"],
        ignored=2,
        missing=["gone.jpg"],
    )
    resolved = resolve_choices(stack[3], pid, [ClassChoice("A", NEW), ClassChoice("B", IGNORE)])
    plan = build_plan(scan, resolved, True, False)
    assert [item.name for item in plan.candidates] == ["a.jpg"] and len(plan.class_ids) == 1
    assert (plan.skipped, plan.ignored, plan.missing, plan.replace_existing) == (3, 2, ["gone.jpg"], True)


def test_the_import_creates_classes_and_labels_every_image_as_human_via_import(stack, pid, tmp_path, dataset):
    root = dataset.build(
        tmp_path / "mt", {"MT_Crack": 3, "MT_Free": 4, "MT_Skip": 2}, inner=("Imgs",), masks=True
    )
    found = scan_folder(check_folder(str(root)), FILE, 2)
    choices = [
        ClassChoice("MT_Crack", NEW, new_name="Trinca"),
        ClassChoice("MT_Free", NEW, new_name="Sem defeito"),
        ClassChoice("MT_Skip", IGNORE),
    ]
    ended = run(stack, pid, found.scan, choices)
    assert ended.state == "done" and ended.result is not None
    result = ended.result
    assert result["counts"]["added"] == 7 and result["counts"]["masks"] == 7
    assert result["labels"]["set"] == 7 and result["labels"]["classes_created"] == ["Trinca", "Sem defeito"]
    assert result["labels"]["skipped"] == 4 and result["labels"]["conflicts"] == []
    assert ended.params["labeled"] == 1 and ended.params["conflicts"] == "keep"
    counts = stack[2].summary(pid)
    names = {item.id: item.name for item in stack[0].get(pid).classes}
    assert {names[key]: value for key, value in counts.per_class.items()} == {"Trinca": 3, "Sem defeito": 4}
    sources = {(source, via) for _, source, via in label_names(stack, pid).values()}
    assert sources == {("human", "import")}
    assert (ended.done, ended.total) == (28, 28)


def test_an_existing_different_class_is_kept_and_listed_unless_replace_is_chosen(
    stack, pid, tmp_path, dataset
):
    projects, images, labels, classes, _ = stack
    root = dataset.build(tmp_path / "ds", {"cats": 2, "dogs": 1})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    run(stack, pid, found.scan, [ClassChoice("cats", NEW), ClassChoice("dogs", NEW)])
    cats = next(item for item in projects.get(pid).classes if item.name == "cats")
    dogs = next(item for item in projects.get(pid).classes if item.name == "dogs")
    # a second import maps both folders to "dogs": the cats conflict, the dog is the same
    again = [ClassChoice("cats", EXISTING, class_id=dogs.id), ClassChoice("dogs", EXISTING, class_id=dogs.id)]
    kept = run(stack, pid, found.scan, again)
    assert kept.result is not None
    stats = kept.result["labels"]
    assert (stats["kept"], stats["same"], stats["set"], stats["replaced"]) == (2, 1, 0, 0)
    assert {item["from"] for item in stats["conflicts"]} == {"cats"}
    assert all(item["kept"] for item in stats["conflicts"])
    assert stats["conflicts"][0]["to"] == "dogs" and stats["conflicts"][0]["image"].endswith(".jpg")
    assert labels.summary(pid).per_class[cats.id] == 2
    replaced = run(stack, pid, found.scan, again, replace=True)
    assert replaced.result is not None and replaced.result["labels"]["replaced"] == 2
    assert not any(item["kept"] for item in replaced.result["labels"]["conflicts"])
    assert labels.summary(pid).per_class[dogs.id] == 3 and labels.summary(pid).per_class[cats.id] == 0
    assert replaced.params["conflicts"] == "replace"


def test_the_same_bytes_in_two_class_folders_keep_the_first_class_and_say_so(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"a": 1, "b": 1})
    (root / "b" / "0.jpg").write_bytes((root / "a" / "0.jpg").read_bytes())
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = run(stack, pid, found.scan, [ClassChoice("a", NEW), ClassChoice("b", NEW)])
    assert ended.result is not None
    stats = ended.result["labels"]
    assert ended.result["counts"]["added"] == 1 and ended.result["counts"]["duplicates"] == 1
    assert stats["set"] == 1 and stats["in_import"] == 1
    assert stats["conflicts"] == [{"image": "0.jpg", "from": "a", "to": "b", "kept": True}]
    assert next(iter(label_names(stack, pid).values()))[0] == "a"


def test_the_same_bytes_twice_in_one_class_are_labelled_once(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"a": 1})
    (root / "a" / "copy.jpg").write_bytes((root / "a" / "0.jpg").read_bytes())
    ended = run(stack, pid, scan_folder(check_folder(str(root)), ROOT, 1).scan, [ClassChoice("a", NEW)])
    assert ended.result is not None and ended.result["labels"]["set"] == 1
    assert ended.result["labels"]["in_import"] == 0


def test_mask_files_that_became_images_get_the_class_of_their_folder(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"a": 2}, masks=True)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = run(stack, pid, found.scan, [ClassChoice("a", NEW)], detect_masks=False)
    assert ended.result is not None and ended.result["counts"]["added"] == 3  # the two masks are equal files
    assert ended.result["counts"]["duplicates"] == 1 and ended.result["labels"]["set"] == 3


def test_a_cancel_keeps_what_was_labelled_and_says_cancelled(stack, pid, tmp_path, dataset, monkeypatch):
    projects, images, labels, classes, scheduler = stack
    root = dataset.build(tmp_path / "ds", {"a": 6})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    reached, gate = threading.Event(), threading.Event()
    real = labels.import_class

    def slow(project_id, image_id, class_id, replace_existing):
        reached.set()
        assert gate.wait(WAIT)
        return real(project_id, image_id, class_id, replace_existing)

    monkeypatch.setattr(labels, "import_class", slow)
    job = submit_import_labeled(
        scheduler, images, labels, classes, pid, found.scan, [ClassChoice("a", NEW)], False, True, {}
    )
    assert reached.wait(WAIT)
    scheduler.cancel(job.id)
    gate.set()
    ended = scheduler.wait(job.id, WAIT)
    assert ended.state == "cancelled" and ended.result is not None and ended.result["cancelled"] is True
    assert ended.result["counts"]["added"] == 6 and ended.result["labels"]["set"] == 1


def test_missing_and_conflicts_are_listed_up_to_a_limit(stack, pid, tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(module, "CONFLICTS_KEPT", 1)
    monkeypatch.setattr(module, "MISSING_KEPT", 1)
    root = dataset.build(tmp_path / "ds", {"a": 3})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    run(stack, pid, found.scan, [ClassChoice("a", NEW)])
    other = stack[3].add(pid, "other")
    scan = Scan(found.scan.candidates, found.scan.keys, 0, ["x.jpg", "y.jpg", "z.jpg"])
    ended = run(stack, pid, scan, [ClassChoice("a", EXISTING, class_id=other.id)])
    assert ended.result is not None
    stats = ended.result["labels"]
    assert len(stats["conflicts"]) == 1 and stats["conflicts_omitted"] == 2
    assert stats["missing"] == ["x.jpg"] and stats["missing_omitted"] == 2 and stats["missing_count"] == 3


def test_the_progress_helper_reserves_room_for_the_label_step():
    seen = []
    partial(module._widen, lambda done, total: seen.append((done, total)), 10)(3, 10)
    assert seen == [(3, 20)]


def test_the_unlabeled_name_is_suggested_and_imports_without_a_label(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"_unlabeled": 2, "cats": 1})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    preview = build_preview(found.scan, [], True)
    suggestions = {group.name: group.suggestion.action for group in preview.groups}
    assert suggestions == {"_unlabeled": UNLABELED, "cats": NEW}
    ended = run(stack, pid, found.scan, [ClassChoice("_unlabeled", UNLABELED), ClassChoice("cats", NEW)])
    assert ended.result is not None and ended.result["counts"]["added"] == 3
    assert ended.result["labels"]["unlabeled"] == 2 and ended.result["labels"]["set"] == 1
    assert class_names(stack, pid) == ["cats"] and stack[2].summary(pid).unlabeled == 2


def test_files_without_a_class_name_are_skipped_unless_asked(stack, pid, tmp_path, dataset, make_image):
    root = dataset.build(tmp_path / "ds", {"a": 1})
    make_image(root / "loose.jpg", seed=7)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    skipped = run(stack, pid, found.scan, [ClassChoice("a", NEW)])
    assert skipped.result is not None and skipped.result["counts"]["added"] == 1
    assert skipped.result["labels"]["skipped"] == 1
    projects, images, labels, classes, scheduler = stack
    job = submit_import_labeled(
        scheduler, images, labels, classes, pid, found.scan, [ClassChoice("a", NEW)], False, True, {}, True
    )
    taken = scheduler.wait(job.id, WAIT)
    assert taken.result is not None and taken.result["counts"]["added"] == 1  # the new one
    assert taken.result["counts"]["duplicates"] == 1
    assert taken.result["labels"]["unlabeled"] == 1 and taken.result["labels"]["skipped"] == 0
    assert labels.summary(pid).total_images == 2 and labels.summary(pid).unlabeled == 1
