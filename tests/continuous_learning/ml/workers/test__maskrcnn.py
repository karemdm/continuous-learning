"""The Mask R-CNN engine without PyTorch: the boxes of masks, the size it works out, how weights are read."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _maskrcnn
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_box_of_a_mask_is_tight_with_the_far_edge_one_pixel_past():
    masks = np.zeros((2, 10, 12), bool)
    masks[0, 2:5, 3:9] = True
    masks[1, 9, 11] = True
    assert _maskrcnn.boxes_of(masks).tolist() == [[3, 2, 9, 5], [11, 9, 12, 10]]


def test_the_resolution_of_the_parameters_wins_over_the_component_and_the_default():
    spec = {"params": {"resolution": 640}, "component": {"detector": {"size": 512}}}
    assert _maskrcnn.MaskRcnnEngine(spec).size == 640
    assert _maskrcnn.MaskRcnnEngine({"component": {"detector": {"size": 384}}}).size == 384
    engine = _maskrcnn.MaskRcnnEngine({})
    assert engine.size == _maskrcnn.DEFAULT_SIZE and engine.check_size() == _maskrcnn.CHECK_SIZE


class FakeTorch:
    """Records how ``torch.load`` was called."""

    def __init__(self):
        self.calls = []

    def load(self, path, map_location, weights_only):
        self.calls.append(weights_only)
        return {"read": weights_only}


def test_the_pinned_sha_is_the_one_of_the_component():
    manifest = Path(RUN_SCRIPT).parent.parent / "components" / "maskrcnn.json"
    assert _maskrcnn.COCO_SHA256 in json.dumps(json.loads(manifest.read_text(encoding="utf-8")))


def test_a_zip_state_dict_is_read_with_weights_only(tmp_path):
    path = tmp_path / "w.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("w/data.pkl", b"x")
    torch = FakeTorch()
    assert _maskrcnn.read_state(path, torch) == {"read": True}


def test_an_older_pickle_is_read_only_when_it_is_the_pinned_file(tmp_path, monkeypatch):
    path = tmp_path / "w.pth"
    path.write_bytes(b"not a zip")
    torch = FakeTorch()
    with pytest.raises(ValueError, match="official COCO"):
        _maskrcnn.read_state(path, torch)
    assert torch.calls == []
    monkeypatch.setattr(_maskrcnn, "COCO_SHA256", _maskrcnn.sha256_of(path))
    assert _maskrcnn.read_state(path, torch) == {"read": False}
