"""Tests of projects.image_trash."""

import pytest

from continuous_learning.core.errors_projects import ProjectBusy
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.image_trash import ImageTrash
from continuous_learning.data.media.image_trash_file import read_trash, write_trash
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_models import Task, jobs_of
from continuous_learning.projects.tasks import RESTORED_NAME, Tasks


@pytest.fixture
def world(tmp_path, make_image):
    """A project with three real images and a second project that lists the first of them too."""
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        tasks = Tasks(projects, images)
        images.add_removal_listener(labels.discard)
        images.add_removal_listener(tasks.discard)
        project = projects.create("P").id
        other = projects.create("Other").id
        src = tmp_path / "src"
        for n in range(3):
            make_image(src / f"{n}.jpg", seed=n)
        found = collect([src])
        images.ingest(project, found.candidates, ignored=found.ignored)
        shared = collect([src / "0.jpg"])
        images.ingest(other, shared.candidates, ignored=shared.ignored)
        yield projects, images, ImageTrash(images, tasks), project, other


def test_a_moved_image_leaves_the_project_and_keeps_its_labels_and_files(world):
    projects, images, trash, project, _ = world
    ids = list(images.load(project))
    label_file = projects.path_of(project) / "labels" / f"{ids[1]}.json"
    label_file.parent.mkdir(exist_ok=True)
    label_file.write_text("{}")
    assert trash.move(project, [ids[1], "f" * 16]) == [ids[1]]
    assert list(images.load(project)) == [ids[0], ids[2]]
    assert [item.record.id for item in trash.entries(project)] == [ids[1]]
    assert label_file.is_file() and images.original_of(ids[1])[1].is_file()  # still served for the Trash view


def test_the_images_of_one_deletion_are_listed_by_name(world):
    _, images, trash, project, _ = world
    names = {image_id: record.name for image_id, record in images.load(project).items()}
    trash.move(project, sorted(names, key=names.get, reverse=True))
    assert [names[item.record.id] for item in trash.entries(project)] == ["0.jpg", "1.jpg", "2.jpg"]


def test_restore_puts_images_back_and_empties_their_entries(world):
    _, images, trash, project, _ = world
    ids = list(images.load(project))
    trash.move(project, ids[:2])
    assert trash.restore(project, [ids[0], ids[0], "f" * 16]) == [ids[0]]
    assert set(images.load(project)) == {ids[0], ids[2]}
    assert [item.record.id for item in trash.entries(project)] == [ids[1]]
    assert trash.restore(project) == [ids[1]]  # no ids: the whole trash
    assert trash.entries(project) == []


def test_restored_images_go_back_to_their_job_or_to_one_task_when_theirs_is_gone(world):
    _, images, trash, project, _ = world
    ids = list(images.load(project))
    trash.tasks.save(project, 2, (Task(1, "Task 1", "t", 2, tuple(ids)),))
    trash.move(project, [ids[0], ids[2]])
    trash.restore(project, [ids[0]])
    trash.restore(project, [ids[2]])
    (task,) = trash.tasks.load(project)
    assert [job.images for job in jobs_of(task)] == [(ids[1], ids[0]), (ids[2],)]
    folder = trash.images.projects.path_of(project)
    trash.move(project, ids)
    write_trash(folder, read_trash(folder))  # a trash that did not keep the task (or saved before it did)
    trash.restore(project, ids[:2])
    assert [(item.name, set(item.images)) for item in trash.tasks.load(project)] == [
        (RESTORED_NAME, set(ids[:2]))
    ]


def test_a_task_the_trash_emptied_comes_back_with_its_name_jobs_and_states(world):
    _, images, trash, project, _ = world
    ids = list(images.load(project))
    trash.tasks.save(project, 3, (Task(1, "Scans", "t", 2, tuple(ids), job_states=((2, "done"),)),))
    trash.move(project, [ids[1]])
    trash.move(project, [ids[0], ids[2]])  # the last images: the task leaves the project
    assert trash.tasks.load(project) == []
    trash.restore(project)
    (task,) = trash.tasks.load(project)
    assert (task.id, task.name, task.job_states) == (1, "Scans", ((2, "done"),))
    assert [job.images for job in jobs_of(task)] == [(ids[0], ids[1]), (ids[2],)]
    trash.move(project, ids)
    trash.restore(project, [ids[2]])  # part of it: the task comes back with the jobs of those images
    assert [(item.id, item.name, item.images, item.job_states) for item in trash.tasks.load(project)] == [
        (1, "Scans", (ids[2],), ((1, "done"),))
    ]


def test_empty_deletes_for_good_what_no_other_project_lists(world):
    projects, images, trash, project, _ = world
    ids = list(images.load(project))
    label_file = projects.path_of(project) / "labels" / f"{ids[1]}.json"
    label_file.parent.mkdir(exist_ok=True)
    label_file.write_text("{}")
    records = {key: images.load(project)[key] for key in ids}
    trash.move(project, ids)
    assert trash.empty(project, [ids[1]]) == [ids[1]]
    assert not label_file.exists() and not images.original_path(ids[1], records[ids[1]].extension).exists()
    assert trash.empty(project) == [ids[0], ids[2]]
    shared = images.original_path(ids[0], records[ids[0]].extension)
    assert shared.is_file()  # the other project lists it
    assert trash.entries(project) == []


def test_the_files_of_a_trashed_image_are_not_freed_by_another_project(world):
    _, images, trash, project, other = world
    ids = list(images.load(project))
    record = images.load(project)[ids[0]]
    trash.move(project, [ids[0]])
    images.remove(other, [ids[0]], free=True)
    assert images.original_path(ids[0], record.extension).is_file()  # the trash of the first still holds it


def test_a_busy_project_refuses_every_change(world):
    projects, images, trash, project, _ = world
    ids = list(images.load(project))
    trash.move(project, [ids[0]])
    projects.add_busy_source(lambda pid: ["a job"] if pid == project else [])
    for action in (
        lambda: trash.move(project, [ids[1]]),
        lambda: trash.restore(project, [ids[0]]),
        lambda: trash.empty(project),
    ):
        with pytest.raises(ProjectBusy):
            action()
    assert list(images.load(project)) == [ids[1], ids[2]] and len(trash.entries(project)) == 1


def test_a_check_that_only_reads_the_images_does_not_keep_them_from_the_trash(world):
    projects, images, trash, project, _ = world
    ids = list(images.load(project))
    projects.add_busy_source(lambda pid: ["curation_health"] if pid == project else [])
    assert trash.move(project, [ids[0]]) == [ids[0]]  # the files stay in the trash, the check can go on
    for action in (lambda: trash.restore(project, [ids[0]]), lambda: trash.empty(project)):
        with pytest.raises(ProjectBusy):
            action()
    projects.add_busy_source(lambda pid: ["ml_embed"] if pid == project else [])
    with pytest.raises(ProjectBusy):
        trash.move(project, [ids[1]])  # a job that writes still keeps them in
