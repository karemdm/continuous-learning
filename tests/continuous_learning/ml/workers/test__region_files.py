"""The files of the region workers: an unreadable image is a warning, and a stopped folder resumes."""

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers._protocol import Session

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _common
    import _region_files
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))

OLD = 1_000_000_000


def items(tmp_path):
    good = tmp_path / "good.png"
    Image.new("RGB", (8, 6), (10, 20, 30)).save(good)
    (tmp_path / "bad.png").write_bytes(b"not an image")
    return [{"id": "g", "path": str(good)}, {"id": "b", "path": str(tmp_path / "bad.png")}]


def warnings(stream):
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    return [line for line in lines if line.get("type") == "warning"]


def test_an_unreadable_image_is_a_warning_once_and_none(tmp_path):
    good, bad = items(tmp_path)
    stream = io.StringIO()
    session = Session("j1", stream)
    assert _region_files.open_image(good, session).size == (8, 6)
    assert _region_files.open_image(bad, session) is None
    assert _region_files.open_image({"image_id": "b", "path": bad["path"]}, session, warn=False) is None
    assert [line["code"] for line in warnings(stream)] == ["bad_image"]


def test_a_folder_keeps_the_files_already_written_and_skips_the_unreadable(tmp_path):
    target = tmp_path / "regions"
    target.mkdir()
    probs = np.ones((1, 2, 2), dtype=np.float16)
    np.savez(target / "g.npz", classes=np.array(["a"], dtype="U32"), probs=probs)
    os.utime(target / "g.npz", (OLD, OLD))
    _common.folder_stamp(target).write_text("s1", encoding="utf-8")  # written for the same inputs
    painted = []
    result = _region_files.predict_folder(
        target,
        ["a"],
        items(tmp_path),
        Session("j1", io.StringIO()),
        lambda item, _: painted.append(item) or probs,
        "s1",
    )
    assert result == {"predicted": 1, "skipped": ["b"]} and painted == []
    assert (target / "g.npz").stat().st_mtime == OLD
