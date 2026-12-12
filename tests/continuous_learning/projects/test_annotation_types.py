import pytest

from continuous_learning.core.errors_projects import (
    LastType,
    ProjectBusy,
    TypeExists,
    TypeHasLabels,
    TypeNotEmpty,
    TypeNotFound,
)
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes import filters as labels_module
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects import annotation_types as types_module
from continuous_learning.projects import project_models as projects_module
from continuous_learning.projects.annotation_types import AnnotationTypes, TypeKind, catalogue
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects


def fake_images(projects, project_id, count):
    """Write an ``images.json`` of ``count`` images without any file (a label needs only the index)."""
    ids = [f"{n:016x}" for n in range(1, count + 1)]
    records = {key: ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "t", "g") for key in ids}
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project_id) / "images.json", data)
    return ids


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def labels(projects):
    return Labels(projects, Images(projects))


@pytest.fixture
def classes(projects, labels):
    return Classes(projects, labels.count_class)


@pytest.fixture
def store(projects, labels):
    return AnnotationTypes(projects, labels)


@pytest.fixture
def with_detection(monkeypatch):
    """Make ``detection`` available (and able to take image classes), as a later release will."""
    available = ("classification", "detection")
    monkeypatch.setattr(projects_module, "AVAILABLE_TYPES", available)
    monkeypatch.setattr(types_module, "AVAILABLE_TYPES", available)
    monkeypatch.setattr(labels_module, "IMAGE_CLASS_TYPES", frozenset(available))


def test_the_catalogue_lists_every_kind_with_its_availability():
    kinds = catalogue()
    assert kinds[0] == TypeKind("classification", True)
    assert [kind.id for kind in kinds] == [
        "classification",
        "detection",
        "segmentation",
        "anomaly",
    ]
    assert all(kind.available for kind in kinds)


def test_list_and_info_give_the_classes_and_the_labelled_images(store, projects, classes, labels):
    pid = projects.create("A").id
    crack = classes.add(pid, "Crack")
    ids = fake_images(projects, pid, 3)
    labels.bulk_set(pid, ids[:2], crack.id)
    (info,) = store.list_types(pid)
    assert (info.id, info.available, info.classes, info.labeled) == ("classification", True, (crack,), 2)
    with pytest.raises(TypeNotFound):
        store.info(pid, "detection")


def test_add_gives_the_new_empty_type(store, projects, with_detection):
    pid = projects.create("A").id
    added = store.add(pid, "detection")
    assert (added.id, added.classes, added.labeled) == ("detection", (), 0)
    assert [info.id for info in store.list_types(pid)] == ["classification", "detection"]
    with pytest.raises(TypeExists):
        store.add(pid, "detection")


def test_a_type_with_labels_is_removed_only_with_the_right_count(
    store, projects, classes, labels, with_detection
):
    pid = projects.create("A", types=["classification", "detection"]).id
    box = classes.add(pid, "Box", annotation_type="detection")
    ids = fake_images(projects, pid, 3)
    labels.bulk_set(pid, ids[:2], box.id, annotation_type="detection")
    for confirm in (None, 1, 3):
        with pytest.raises(TypeHasLabels) as caught:
            store.remove(pid, "detection", confirm)
        assert (caught.value.code, caught.value.params) == (
            "type_has_labels",
            {"type": "detection", "count": 2},
        )
    assert projects.get(pid).types == ("classification", "detection")
    assert store.remove(pid, "detection", 2) == 2
    project = projects.get(pid)
    assert project.types == ("classification",) and project.classes == ()
    assert labels.get(pid, ids[0]).rev == 0  # the classification label was never touched


def test_a_type_without_labels_needs_no_confirmation(store, projects, with_detection):
    pid = projects.create("A", types=["classification", "detection"]).id
    assert store.remove(pid, "detection") == 0
    with pytest.raises(LastType):
        store.remove(pid, "classification")


def test_remove_checks_the_type_and_the_jobs_before_counting(store, projects, with_detection):
    pid = projects.create("A", types=["classification", "detection"]).id
    with pytest.raises(TypeNotFound):
        store.remove(pid, "segmentation")
    projects.mark_busy(pid, "import")
    with pytest.raises(ProjectBusy):
        store.remove(pid, "detection")


def test_change_puts_the_new_type_in_place_with_the_same_classes(store, projects, classes, with_detection):
    pid = projects.create("A").id
    crack = classes.add(pid, "Crack")
    assert store.info(pid, "classification").changeable is True
    moved = store.change(pid, "classification", "detection")
    assert (moved.id, [item.id for item in moved.classes]) == ("detection", [crack.id])
    assert projects.get(pid).types == ("detection",)


def test_change_is_refused_while_the_type_holds_work(projects, labels, classes, with_detection):
    pid = projects.create("A").id
    learned = AnnotationTypes(projects, labels, lambda project_id, annotation_type: 1)
    assert learned.info(pid, "classification").changeable is False
    with pytest.raises(TypeNotEmpty):
        learned.change(pid, "classification", "detection")
    free = AnnotationTypes(projects, labels)
    crack = classes.add(pid, "Crack")
    labels.bulk_set(pid, fake_images(projects, pid, 1), crack.id)
    with pytest.raises(TypeNotEmpty) as caught:
        free.change(pid, "classification", "detection")
    assert caught.value.params == {"type": "classification"}
    projects.mark_busy(pid, "import")
    with pytest.raises(ProjectBusy):
        free.change(pid, "classification", "detection")
