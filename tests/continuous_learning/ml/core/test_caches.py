import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import CacheBusy, CacheNotClearable
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import caches


def queue(*states):
    return SimpleNamespace(
        list=lambda *_: [SimpleNamespace(kind=kind, state=state) for kind, state in states], hold=nullcontext
    )


@pytest.fixture
def home(tmp_path):
    """A home with something in each cache, and a file of the person's own next to it."""
    root = tmp_path / "ws"
    for name in ("pip", "hf", "torch", "embeddings", "thumbs"):
        (root / "cache" / name / "sub").mkdir(parents=True)
        (root / "cache" / name / "sub" / "f.bin").write_bytes(b"x")
        (root / "cache" / name / "top.bin").write_bytes(b"x")
    (root / "runs" / "j0001" / "out").mkdir(parents=True)
    (root / "runs" / "j0001" / "out" / "model.onnx").write_bytes(b"x")
    (root / "projects").mkdir()
    (root / "projects" / "keep.txt").write_text("labels")
    return root


IMAGES = SimpleNamespace(projects=SimpleNamespace(list_projects=lambda: []))
IDLE = queue()
FAMILIES = Families()


def test_the_allowlist_is_closed_and_only_the_embeddings_take_a_project(home):
    assert caches.KINDS == ("weights", "pip", "hub", "embeddings", "thumbs", "runs", "trash")
    with pytest.raises(ValueError):
        caches.clear(IDLE, home, IMAGES, FAMILIES, "projects")
    with pytest.raises(InvalidRequest):
        caches.clear(IDLE, home, IMAGES, FAMILIES, "thumbs", "p0001")
    assert (home / "cache" / "thumbs" / "top.bin").is_file()


@pytest.mark.parametrize(
    ("kind", "gone", "kept", "freed"),
    [
        ("pip", ["pip"], ["hf", "torch", "embeddings", "thumbs"], 2),
        ("hub", ["hf", "torch"], ["pip", "embeddings", "thumbs"], 4),
        ("embeddings", ["embeddings"], ["pip", "hf", "thumbs"], 2),
        ("thumbs", ["thumbs"], ["pip", "hf", "embeddings"], 2),
    ],
)
def test_one_kind_empties_its_folders_and_no_other(home, kind, gone, kept, freed):
    assert caches.clear(IDLE, home, IMAGES, FAMILIES, kind) == {"kind": kind, "bytes": freed}
    for name in gone:
        assert (home / "cache" / name).is_dir() and not any((home / "cache" / name).iterdir())
    for name in kept:
        assert (home / "cache" / name / "top.bin").is_file()
    assert (home / "projects" / "keep.txt").read_text() == "labels"


def test_the_report_says_which_caches_hold_something_and_how_many_files(home):
    first = caches.report(IDLE, home, IMAGES, FAMILIES)
    assert first == {
        "busy": None,
        "weights": {"used": 0, "unused": 0, "files": [], "used_bytes": 0, "unused_bytes": 0},
        "embeddings": first["embeddings"],
        "caches": {
            "pip": True,
            "hub": True,
            "embeddings": True,
            "thumbs": True,
            "runs": True,
            "trash": False,
        },
        "files": first["files"],
        "paths": first["paths"],
    }
    assert first["files"]["trash"] == 0 and all(
        first["files"][kind] > 0 for kind in ("pip", "hub", "thumbs", "runs")
    )
    long = home.resolve()  # the long form of the home, never the short NAME~1 of Windows
    assert first["paths"] == {
        "pip": [str(long / "cache" / "pip")],
        "hub": [str(long / "cache" / "hf"), str(long / "cache" / "torch")],
        "embeddings": [str(long / "cache" / "embeddings")],
        "thumbs": [str(long / "cache" / "thumbs")],
        "runs": [str(long / "runs")],
        "weights": [str(long / "cache" / "weights")],
        "trash": [str(long / "trash")],
        "home": [str(long)],
    }
    caches.clear(IDLE, home, IMAGES, FAMILIES, "pip")
    after = caches.report(IDLE, home, IMAGES, FAMILIES)
    assert after["caches"]["pip"] is False and after["files"]["pip"] == 0


def test_the_weights_report_is_the_weights_of_the_full_report(home):
    folder = home / "cache" / "weights"
    folder.mkdir()
    (folder / "net-big-12345678.bin").write_bytes(b"x" * 10)
    assert (
        caches.weights_report(home, IMAGES, FAMILIES)
        == caches.report(IDLE, home, IMAGES, FAMILIES)["weights"]
    )
    assert caches.weights_report(home, IMAGES, FAMILIES)["unused"] == 1


def test_the_run_folders_left_by_jobs_are_cleared_and_the_caches_stay(home):
    assert caches.clear(IDLE, home, IMAGES, FAMILIES, "runs") == {"kind": "runs", "bytes": 1}
    assert (home / "runs").is_dir() and not any((home / "runs").iterdir())
    assert (home / "cache" / "thumbs" / "top.bin").is_file()
    assert caches.report(IDLE, home, IMAGES, FAMILIES)["caches"]["runs"] is False


def test_a_missing_folder_is_nothing_to_clear(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    assert caches.clear(IDLE, root, IMAGES, FAMILIES, "pip") == {"kind": "pip", "bytes": 0}
    assert caches.report(IDLE, root, IMAGES, FAMILIES)["caches"]["pip"] is False


def test_nothing_is_cleared_while_a_job_runs(home):
    with pytest.raises(CacheBusy):
        caches.clear(queue(("ml_embed", "running")), home, IMAGES, FAMILIES, "thumbs")
    assert (home / "cache" / "thumbs" / "top.bin").is_file()


def make_link(link, target):
    """Make a symbolic link, or a junction where the system does not allow symbolic links for the user."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def test_a_cache_folder_that_is_a_link_is_refused_and_its_target_stays(home, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "mine.txt").write_text("mine")
    (home / "cache" / "pip").rename(home / "cache" / "pip-old")
    make_link(home / "cache" / "pip", outside)
    with pytest.raises(CacheNotClearable):
        caches.clear(IDLE, home, IMAGES, FAMILIES, "pip")
    assert (outside / "mine.txt").read_text() == "mine"
    assert caches.report(IDLE, home, IMAGES, FAMILIES)["caches"]["pip"] is False


def test_a_link_above_the_folder_is_refused(home, tmp_path):
    outside = tmp_path / "outside"
    (outside / "thumbs").mkdir(parents=True)
    (outside / "thumbs" / "mine.txt").write_text("mine")
    (home / "cache").rename(tmp_path / "moved")
    make_link(home / "cache", outside)
    with pytest.raises(CacheNotClearable):
        caches.clear(IDLE, home, IMAGES, FAMILIES, "thumbs")
    assert (outside / "thumbs" / "mine.txt").read_text() == "mine"


def test_a_link_inside_a_cache_is_removed_and_never_followed(home, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "mine.txt").write_text("mine")
    make_link(home / "cache" / "thumbs" / "linked", outside)
    caches.clear(IDLE, home, IMAGES, FAMILIES, "thumbs")
    assert not (home / "cache" / "thumbs" / "linked").exists()
    assert (outside / "mine.txt").read_text() == "mine"


def test_a_cache_that_is_a_file_is_refused(home):
    (home / "cache" / "pip" / "sub" / "f.bin").unlink()
    (home / "cache" / "pip" / "sub").rmdir()
    (home / "cache" / "pip" / "top.bin").unlink()
    (home / "cache" / "pip").rmdir()
    (home / "cache" / "pip").write_text("file")
    with pytest.raises(CacheNotClearable):
        caches.clear(IDLE, home, IMAGES, FAMILIES, "pip")


def test_the_person_pip_cache_is_not_a_folder_of_the_allowlist():
    inside = {"cache", "runs", "trash"}  # the caches, the run folders of the jobs and the deleted projects
    assert all(relative.parts[0] in inside for folders in caches.FOLDERS.values() for relative in folders)
    assert os.path.isabs(str(caches.FOLDERS["pip"][0])) is False
