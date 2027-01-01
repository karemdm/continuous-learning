"""Tests of the follow of one object through the frames of a video (``_sam_video``), fake follower."""

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import load_worker

video = load_worker("_sam_video")


class Session:
    """A protocol session that records the progress and cancels once asked."""

    def __init__(self, cancel=False):
        self.seen = []
        self.cancel = cancel

    def progress(self, phase, done, total):
        self.seen.append((phase, done, total))

    def cancelled(self):
        return self.cancel


def frames(tmp_path, count):
    found = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for number in range(count):
        path = tmp_path / f"f{number}.jpg"
        Image.fromarray(np.full((30, 40, 3), 40 * number, dtype=np.uint8)).save(path)
        found.append({"id": f"i{number}", "path": str(path)})
    return found


def spec_of(tmp_path, count, prompt, **test):
    return {
        "inputs": {"frames": frames(tmp_path, count), "prompt": prompt},
        "out_dir": str(tmp_path / "out"),
        "test": {"fake": True, **test},
    }


def test_a_mask_is_followed_until_the_object_is_lost(tmp_path):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[5:15, 10:20] = True
    Image.fromarray(pixels).save(tmp_path / "prompt.png")
    session = Session()
    result = video.propagate(spec_of(tmp_path, 5, {"mask": str(tmp_path / "prompt.png")}, lost_at=3), session)
    assert [item["id"] for item in result["frames"]] == ["i1", "i2"]
    assert (result["total"], result["lost"], result["cancelled"]) == (4, True, False)
    written = np.asarray(Image.open(result["frames"][0]["png"])) > 0
    assert np.array_equal(written, pixels) and session.seen[0] == ("propagate", 0, 4)


def test_a_box_is_followed_to_the_last_frame_and_a_cancel_writes_nothing(tmp_path):
    result = video.propagate(spec_of(tmp_path, 3, {"box": [4, 2, 12, 9]}), Session())
    assert [item["position"] for item in result["frames"]] == [1, 2] and result["lost"] is False
    assert (np.asarray(Image.open(result["frames"][1]["png"])) > 0).sum() == 8 * 7
    stopped = video.propagate(spec_of(tmp_path / "c", 3, {"box": [4, 2, 12, 9]}), Session(cancel=True))
    assert (stopped["frames"], stopped["cancelled"]) == ([], True)


def test_the_lazy_frames_read_one_frame_when_asked_and_keep_two(tmp_path):
    torch = pytest.importorskip("torch")
    paths = [item["path"] for item in frames(tmp_path, 3)]
    lazy = video.LazyFrames(torch, paths, 16)
    assert len(lazy) == 3 and tuple(lazy[0].shape) == (3, 16, 16)
    assert lazy[1] is not lazy[2]
    assert sorted(lazy.kept) == [1, 2]
    assert video.loaded((lazy, 30, 40), image_size=16) == (lazy, 30, 40)
