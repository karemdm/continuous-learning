import threading

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors import ClassNotFound, ImportInProgress, InvalidRequest, NameEmpty
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.importing.classification import labeled_import as module
from continuous_learning.data.importing.classification.labeled_folder import FILE, ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import (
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
    suggest_class,
)
from continuous_learning.data.media.image_collect import check_folder, hash_file
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.groups import save_groups
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import Tasks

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


def test_anomaly_preview_maps_names_to_normal_or_a_defect_class_never_a_new_class(stack, tmp_path, dataset):
    projects = stack[0]
    anomaly = projects.create("Tiles anomaly", types=["anomaly"]).id
    root = dataset.build(
        tmp_path / "mt", {"MT_Free": 1, "MT_Crack": 1, "Good": 1, "OK": 1, "Scratch": 1}, inner=("Imgs",)
    )
    found = scan_folder(check_folder(str(root)), FILE, 2)
    classes_of = projects.get(anomaly).classes_of("anomaly")
    normal, defect = classes_of[0], classes_of[1]
    assert normal.reserved and not defect.reserved
    preview = build_preview(found.scan, classes_of, False)
    by_name = {group.name: group.suggestion for group in preview.groups}
    assert {name: item.action for name, item in by_name.items()} == dict.fromkeys(by_name, EXISTING)
    for name in ("MT_Free", "Good", "OK"):
        assert by_name[name].class_id == normal.id
    for name in ("MT_Crack", "Scratch"):
        assert by_name[name].class_id == defect.id


UNLABELED_FOLDERS = (
    "_unlabeled",
    "Unlabeled",
    "unlabeled",
    "UNLABELLED",
    "Unknown",
    "no label",
    "No_Label",
    "Sem rótulo",
)


@pytest.mark.parametrize("types", [["anomaly"], ["segmentation"]])
@pytest.mark.parametrize("folder", UNLABELED_FOLDERS)
def test_a_folder_that_says_the_images_have_no_label_is_proposed_as_unlabeled(stack, types, folder):
    projects = stack[0]
    pid = projects.create("Tiles", types=types).id
    classes_of = projects.get(pid).classes_of(types[0])
    assert suggest_class(classes_of, folder, folder).action == UNLABELED
    assert (
        suggest_class(classes_of, f"MT_{folder}", folder).action == UNLABELED
    )  # with a shared prefix cut off


def test_a_name_that_only_contains_the_word_is_not_unlabeled_and_a_class_of_that_name_wins(stack):
    projects, _, _, classes, _ = stack
    pid = projects.create("Tiles", types=["segmentation"]).id
    assert suggest_class([], "Unknown defect", "Unknown defect").action == NEW
    assert suggest_class([], "labeled", "labeled").action == NEW
    unknown = classes.add(pid, "Unknown", annotation_type="segmentation")
    found = suggest_class(projects.get(pid).classes_of("segmentation"), "unknown", "unknown")
    assert found.action == EXISTING and found.class_id == unknown.id


def test_anomaly_preview_uses_the_defect_class_that_has_the_name_of_the_folder(stack, tmp_path, dataset):
    projects, _, _, classes, _ = stack
    anomaly = projects.create("Tiles anomaly", types=["anomaly"]).id
    crack = classes.add(anomaly, "Crack", annotation_type="anomaly")
    root = dataset.build(tmp_path / "mt", {"Crack": 1, "Fray": 1}, inner=("Imgs",))
    found = scan_folder(check_folder(str(root)), FILE, 2)
    classes_of = projects.get(anomaly).classes_of("anomaly")
    by_name = {group.name: group.suggestion for group in build_preview(found.scan, classes_of, False).groups}
    assert by_name["Crack"].class_id == crack.id
    assert by_name["Fray"].class_id == classes_of[1].id  # the first defect class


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
    assert (ended.done, ended.total) == (7, 7)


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

    def slow(project_id, image_id, class_id, replace_existing, annotation_type):
        reached.set()
        assert gate.wait(WAIT)
        return real(project_id, image_id, class_id, replace_existing, annotation_type=annotation_type)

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


def test_the_preview_counts_what_the_import_will_do_with_a_picture_named_like_a_mask(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "ds", {"a": 2}, masks=True)
    data = np.random.default_rng(3).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    Image.fromarray(data).save(root / "a" / "0.png")  # replaces the mask of 0.jpg by a photograph
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    preview = build_preview(found.scan, [], True)
    assert (preview.total_images, preview.total_masks, preview.masks_unsure) == (3, 1, 1)
    ended = run(stack, pid, found.scan, [ClassChoice("a", NEW)])
    assert ended.result is not None
    counts = ended.result["counts"]
    assert counts["added"] + counts["duplicates"] == preview.total_images
    assert counts["masks"] == preview.total_masks and counts["masks_unsure"] == preview.masks_unsure


def test_a_choice_for_a_name_that_was_not_found_creates_no_class(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "ds", {"a": 2})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice("a", NEW), ClassChoice("images", NEW), ClassChoice("masks", NEW, new_name="Masks")]
    ended = run(stack, pid, found.scan, choices)
    assert ended.state == "done" and class_names(stack, pid) == ["a"]
    assert ended.result is not None and ended.result["labels"]["classes_created"] == ["a"]


def test_the_name_of_a_choice_is_still_checked_when_it_was_not_found(stack, pid):
    _, _, _, classes, _ = stack
    with pytest.raises(NameEmpty):
        resolve_choices(classes, pid, [ClassChoice("zzz", NEW, new_name=" ")], {"a"})
    assert class_names(stack, pid) == []


def test_a_labeled_import_is_refused_before_creating_classes_while_another_import_is_queued(
    stack, pid, tmp_path, dataset
):
    projects, images, labels, classes, scheduler = stack
    root = dataset.build(tmp_path / "ds", {"a": 2})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    started, gate = threading.Event(), threading.Event()

    def hold(context):
        started.set()
        assert gate.wait(WAIT)
        return {}

    scheduler.submit("demo", hold)
    assert started.wait(WAIT)  # the lane is busy, so the first import stays queued
    first = submit_import_labeled(
        scheduler, images, labels, classes, pid, found.scan, [ClassChoice("a", NEW)], False, True, {}
    )
    with pytest.raises(ImportInProgress):
        submit_import_labeled(
            scheduler,
            images,
            labels,
            classes,
            pid,
            found.scan,
            [ClassChoice("a", NEW, new_name="Other")],
            False,
            True,
            {},
        )
    assert class_names(stack, pid) == ["a"]  # the refused request created nothing
    gate.set()
    assert scheduler.wait(first.id, WAIT).state == "done"


def test_a_labelled_import_makes_one_task_and_a_repeat_makes_none(stack, pid, tmp_path, dataset):
    projects, images, labels, classes, scheduler = stack
    tasks = Tasks(projects, images)
    root = dataset.build(tmp_path / "src", {"Crack": 3, "Free": 2})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice("Crack", NEW), ClassChoice("Free", NEW)]

    def queue(target):
        job = submit_import_labeled(
            scheduler, images, labels, classes, pid, found.scan, choices, False, True, {}, target=target
        )
        return scheduler.wait(job.id, WAIT)

    first = queue(tasks.target(pid, "Tiles", 2))
    assert first.params["task_name"] == "Tiles" and first.params["job_size"] == 2
    assert first.result["task"] == {"id": 1, "name": "Tiles", "images": 5, "open": False}
    assert first.result["labels"]["set"] == 5
    again = queue(tasks.target(pid))
    assert again.result["counts"]["duplicates"] == 5 and again.result["task"] is None
    (task,) = tasks.load(pid)
    assert (task.name, task.job_size, len(task.images)) == ("Tiles", 2, 5)
    assert list(task.images) == list(images.load(pid))


def purpose_run(stack, pid, scan, purpose, per_class=5, seed=None):
    projects, images, labels, classes, scheduler = stack
    choices = [ClassChoice("Crack", NEW), ClassChoice("Free", NEW)]
    job = submit_import_labeled(
        scheduler,
        images,
        labels,
        classes,
        pid,
        scan,
        choices,
        False,
        False,
        {},
        purpose=purpose,
        per_class=per_class,
        seed=seed,
    )
    return scheduler.wait(job.id, WAIT)


def test_teaching_from_a_few_keeps_the_rest_as_reference_and_a_repeat_keeps_the_choice(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "src", {"Crack": 12, "Free": 3})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = purpose_run(stack, pid, found.scan, "teach_some")
    labels = ended.result["labels"]
    assert (labels["purpose"], labels["per_class"], labels["taught"], labels["reference"]) == (
        "teach_some",
        5,
        8,
        7,
    )
    assert ended.params["purpose"] == "teach_some" and ended.params["seed"] == labels["seed"]
    summary = stack[2].summary(pid)
    assert summary.labeled == 8 and summary.per_class == {"c001": 5, "c002": 3}
    assert (summary.reference.total, summary.reference.per_class) == (7, {"c001": 7, "c002": 0})
    taught = set(stack[2].support(pid))
    again = purpose_run(stack, pid, found.scan, "teach_some")
    assert again.result["counts"]["duplicates"] == 15 and again.result["labels"]["same"] == 8
    assert set(stack[2].support(pid)) == taught and stack[2].summary(pid).reference.total == 7


def test_teaching_from_a_few_in_an_anomaly_project_teaches_with_normal_images_only(stack, tmp_path, dataset):
    projects, _, labels, _, scheduler = stack
    anomaly = projects.create("Tiles anomaly", types=["anomaly"]).id
    normal, defect = projects.get(anomaly).classes_of("anomaly")
    root = dataset.build(tmp_path / "src", {"Free": 12, "Crack": 4})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice("Free", EXISTING, normal.id), ClassChoice("Crack", EXISTING, defect.id)]
    job = submit_import_labeled(
        scheduler,
        stack[1],
        labels,
        stack[3],
        anomaly,
        found.scan,
        choices,
        False,
        False,
        {},
        purpose="teach_some",
        per_class=5,
        annotation_type="anomaly",
    )
    result = scheduler.wait(job.id, WAIT).result["labels"]
    assert (result["taught"], result["reference"]) == (5, 11)
    summary = labels.summary(anomaly, annotation_type="anomaly")
    assert summary.per_class == {normal.id: 5, defect.id: 0}  # no Defect image teaches
    assert summary.reference.per_class == {
        normal.id: 7,
        defect.id: 4,
    }  # every Defect image is kept to measure


def test_keeping_all_to_measure_teaches_nothing_and_teaching_all_teaches_everything(
    stack, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "src", {"Crack": 4, "Free": 3})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    ended = purpose_run(stack, pid, found.scan, "measure_all")
    assert ended.result["labels"]["taught"] == 0 and ended.result["labels"]["reference"] == 7
    summary = stack[2].summary(pid)
    assert (summary.labeled, summary.reference.total, stack[2].support(pid)) == (0, 7, {})
    stored = [stack[2].get(pid, image).reference for image in stack[1].load(pid)]
    assert {item.via for item in stored} == {"measure_all"}
    purpose_run(stack, pid, found.scan, "teach_all")  # the dataset's own labels now teach: they move
    summary = stack[2].summary(pid)
    assert (summary.labeled, summary.reference.total) == (7, 0)


def test_the_seed_of_the_request_changes_the_draw_and_a_bad_purpose_is_refused(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "src", {"Crack": 12, "Free": 12})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    purpose_run(stack, pid, found.scan, "teach_some", 3, seed=1)
    first = set(stack[2].support(pid))
    other = stack[0].create("Other").id
    same = purpose_run(stack, other, found.scan, "teach_some", 3, seed=1)
    assert set(stack[2].support(other)) == first and same.result["labels"]["seed"] == 1
    third = stack[0].create("Third").id
    purpose_run(stack, third, found.scan, "teach_some", 3, seed=2)
    assert len(first) == 6 and set(stack[2].support(third)) != first
    projects, images, labels, classes, scheduler = stack
    with pytest.raises(InvalidRequest):
        submit_import_labeled(
            scheduler, images, labels, classes, pid, found.scan, [], False, False, {}, purpose="all"
        )
    with pytest.raises(InvalidRequest):
        submit_import_labeled(
            scheduler, images, labels, classes, pid, found.scan, [], False, False, {}, per_class=0
        )


def test_near_duplicate_groups_spread_the_examples_of_a_class_folder(stack, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "src", {"Crack": 12})
    files = sorted((root / "Crack").glob("*.jpg"), key=lambda path: int(path.stem))
    ids = [hash_file(path) for path in files]
    near = {image_id: ids[(n // 4) * 4] for n, image_id in enumerate(ids)}  # three groups of four
    save_groups(stack[0].path_of(pid), "fp", 0.95, near)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    purpose_run(stack, pid, found.scan, "teach_some", 3, seed=11)
    taught = set(stack[2].support(pid))
    assert len(taught) == 3 and {near[image_id] for image_id in taught} == set(ids[::4])


def test_the_classes_are_set_with_the_labels_unit_so_the_banner_does_not_stay_at_the_images(
    stack, pid, tmp_path, dataset, monkeypatch
):
    projects, images, labels, classes, scheduler = stack
    root = dataset.build(tmp_path / "ds", {"a": 2})
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    seen: list[tuple[str, int, int]] = []
    real = labels.import_class

    def watch(project_id, image_id, class_id, replace_existing, annotation_type):
        current = scheduler.get(job.id)
        seen.append((current.unit, current.done, current.total))
        return real(project_id, image_id, class_id, replace_existing, annotation_type=annotation_type)

    monkeypatch.setattr(labels, "import_class", watch)
    job = submit_import_labeled(
        scheduler, images, labels, classes, pid, found.scan, [ClassChoice("a", NEW)], False, True, {}
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    assert seen and {unit for unit, _, _ in seen} == {"labels"}
    assert {total for _, _, total in seen} == {2}
