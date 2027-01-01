"""Fixtures of the archive tests: a project with a version, labels, images kept to measure and a tag."""

import json

import pytest

from continuous_learning.archive import scrub
from continuous_learning.archive.scrub import user_names
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.classes.summaries import ClassImport

FAKE_USER = "ana-test-user"
VIDEO_ID = "0123456789abcdef"
VIDEO_BYTES = b"not a real video, only its bytes"


@pytest.fixture
def kit(auto_kit, tmp_path, monkeypatch):
    """A project with a version, labels, images kept to measure and a tag, imported from a folder named after
    a user (``ana-test-user``), so its paths name that user."""
    monkeypatch.setattr(scrub, "user_names", lambda: (*user_names(), FAKE_USER))
    auto_kit.folder = tmp_path / "Users" / FAKE_USER / "Pictures"
    auto_kit.ready()
    extra = auto_kit.add(2)
    for image_id in extra[:2]:
        auto_kit.labels.import_references(
            auto_kit.pid, [ClassImport(image_id, auto_kit.class_ids[0])], "measure_some"
        )
    Tags(auto_kit.projects).add(auto_kit.pid, extra[:3], "sunny")
    return auto_kit


@pytest.fixture
def video_kit(kit):
    """The project of ``kit`` with its first two images taken as frames of a video kept in ``videos/``."""
    folder = kit.project_dir / "videos"
    folder.mkdir()
    (folder / f"{VIDEO_ID}.mp4").write_bytes(VIDEO_BYTES)
    source = str(kit.folder / "clip.mp4")
    about = {
        "format_version": 1,
        "id": VIDEO_ID,
        "name": "clip.mp4",
        "source": source,
        "file": f"{VIDEO_ID}.mp4",
    }
    (folder / f"{VIDEO_ID}.json").write_text(json.dumps(about), encoding="utf-8")
    index = kit.project_dir / "images.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    for frame, image_id in enumerate(list(data["images"])[:2]):
        data["images"][image_id].update(
            group=f"video:{VIDEO_ID}", video=VIDEO_ID, frame=frame * 30, time=frame
        )
    index.write_text(json.dumps(data), encoding="utf-8")
    return kit
