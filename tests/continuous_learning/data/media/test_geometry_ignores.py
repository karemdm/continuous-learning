import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.geometry_ignores import IGNORES_FILE, GeometryIgnores
from continuous_learning.projects.projects import Projects

TYPE = "detection"


UNREADABLE = pytest.mark.parametrize(
    ("content", "error"),
    [("{not json", DamagedFile), (json.dumps({"format_version": 99}), UnsupportedFormatVersion)],
)


@pytest.fixture
def world(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P").id
        yield projects, GeometryIgnores(projects), project


def test_an_object_is_ignored_once_and_keeps_its_time(world):
    _, ignores, project = world
    assert ignores.ignored(project, TYPE) == {}
    assert ignores.ignore(project, TYPE, "a", "o1") is True
    first = ignores._file.load(project)[TYPE]["a"]["o1"]["at"]
    assert ignores.ignore(project, TYPE, "a", "o1") is False
    assert ignores._file.load(project)[TYPE]["a"]["o1"]["at"] == first
    assert ignores.ignore(project, TYPE, "a", "o2") is True
    assert ignores.ignored(project, TYPE)["a"]["o1"] == first and set(
        ignores.ignored(project, TYPE)["a"]
    ) == {"o1", "o2"}


def test_ignores_belong_to_an_annotation_type_and_an_image(world):
    _, ignores, project = world
    ignores.ignore(project, TYPE, "a", "o1")
    assert ignores.ignored(project, "segmentation") == {}
    assert ignores.ignored(project, TYPE).get("b") is None
    assert ignores.unignore(project, "segmentation", "a", "o1") is False
    assert ignores.unignore(project, TYPE, "b", "o1") is False


def test_an_ignore_comes_off_and_no_ignores_leave_no_file(world):
    projects, ignores, project = world
    path = projects.path_of(project) / IGNORES_FILE
    ignores.ignore(project, TYPE, "a", "o1")
    ignores.ignore(project, TYPE, "a", "o2")
    assert ignores.unignore(project, TYPE, "a", "o1") is True
    assert ignores.unignore(project, TYPE, "a", "o1") is False
    assert path.exists()
    ignores.unignore(project, TYPE, "a", "o2")
    assert not path.exists()


def test_the_file_has_the_documented_shape_and_survives_a_new_store(world):
    projects, ignores, project = world
    ignores.ignore(project, TYPE, "a", "o1")
    data = json.loads((projects.path_of(project) / IGNORES_FILE).read_text(encoding="utf-8"))
    assert data["format_version"] == 1
    assert set(data["ignored"][TYPE]["a"]["o1"]) == {"at"}
    assert GeometryIgnores(projects).ignored(project, TYPE) == {
        "a": {"o1": data["ignored"][TYPE]["a"]["o1"]["at"]}
    }


def test_deleting_images_for_good_forgets_their_ignores(world):
    _, ignores, project = world
    ignores.ignore(project, TYPE, "a", "o1")
    ignores.ignore(project, "segmentation", "a", "o1")
    ignores.ignore(project, TYPE, "b", "o1")
    ignores.discard(project, ["a", "zzz"])
    assert {image: set(objects) for image, objects in ignores.ignored(project, TYPE).items()} == {"b": {"o1"}}
    assert ignores.ignored(project, "segmentation") == {}
    ignores.discard(project, ["b"])
    ignores.discard(project, ["b"])
    assert ignores.ignored(project, TYPE) == {}


@UNREADABLE
def test_an_unreadable_file_reads_as_no_ignores_and_is_never_replaced(world, content, error):
    projects, ignores, project = world
    path = projects.path_of(project) / IGNORES_FILE
    path.write_text(content, encoding="utf-8")
    assert ignores.ignored(project, TYPE) == {}
    with pytest.raises(error):
        ignores.ignore(project, TYPE, "a", "o1")
    assert path.read_text(encoding="utf-8") == content
