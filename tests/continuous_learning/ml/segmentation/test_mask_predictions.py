import tracemalloc

import numpy as np
import pytest

from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.ml.segmentation.mask_predictions import (
    BACKGROUND,
    PredictedMask,
    RegionProbs,
    check_files,
    read_instances,
    read_regions,
    region_class_map,
    suppress_masks,
)

SIZE = (6, 4)  # width, height


def runs_of(mask):
    flat = mask.ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size])))
    return np.concatenate(([0], counts)) if flat[0] else counts


def write_instances(folder, name, masks, classes, scores, replace=None):
    folder.mkdir(exist_ok=True)
    runs = [runs_of(mask) for mask in masks]
    arrays = {
        "size": np.array((4, 6), dtype=np.int32),
        "classes": np.array(classes, dtype="U8"),
        "scores": np.array(scores, dtype=np.float32),
        "counts": np.concatenate(runs).astype(np.int64) if runs else np.zeros(0, dtype=np.int64),
        "offsets": np.cumsum([0, *[len(item) for item in runs]]).astype(np.int64),
    }
    arrays.update(replace or {})
    np.savez(folder / f"{name}.npz", **arrays)
    return folder / f"{name}.npz"


def block(top, left, height, width):
    mask = np.zeros((4, 6), dtype=bool)
    mask[top : top + height, left : left + width] = True
    return mask


def test_instances_are_read_best_first_and_empty_ones_dropped(tmp_path):
    path = write_instances(
        tmp_path / "instances",
        "a",
        [block(0, 0, 2, 2), np.zeros((4, 6), dtype=bool), block(2, 3, 2, 3)],
        ["c1", "c1", "c2"],
        [0.4, 0.9, 0.8],
    )
    found = read_instances(path, {"c1", "c2"}, SIZE)
    assert [(item.class_id, round(item.score, 2)) for item in found] == [("c2", 0.8), ("c1", 0.4)]
    assert np.array_equal(found[1].mask, block(0, 0, 2, 2))
    assert [item.class_id for item in read_instances(path, {"c1", "c2"}, SIZE, 0.5)] == ["c2"]


def test_a_file_with_no_object_reads_as_empty(tmp_path):
    path = write_instances(tmp_path / "instances", "a", [], [], [])
    assert read_instances(path, {"c1"}, SIZE) == []


@pytest.mark.parametrize(
    "change",
    [
        {"size": np.array([5, 6], dtype=np.int32)},
        {"classes": np.array(["zz"], dtype="U8")},
        {"scores": np.array([1.5], dtype=np.float32)},
        {"scores": np.array([np.nan], dtype=np.float32)},
        {"offsets": np.array([0, 1], dtype=np.int64)},
        {"counts": np.array([5], dtype=np.int64), "offsets": np.array([0, 1], dtype=np.int64)},
        {"counts": np.array([-4, 28], dtype=np.int64), "offsets": np.array([0, 2], dtype=np.int64)},
        {"classes": np.array([1])},
        {"scores": np.array([1], dtype=np.int32)},
        {"counts": np.array([24.0])},
    ],
)
def test_an_instance_file_that_breaks_the_format_is_refused(tmp_path, change):
    path = write_instances(tmp_path / "instances", "a", [block(0, 0, 2, 2)], ["c1"], [0.5], change)
    with pytest.raises(WorkerProtocol):
        read_instances(path, {"c1"}, SIZE)


def test_unreadable_and_incomplete_files_are_refused(tmp_path):
    folder = tmp_path / "instances"
    folder.mkdir()
    (folder / "a.npz").write_bytes(b"not an archive")
    with pytest.raises(WorkerProtocol) as refused:
        read_instances(folder / "a.npz", {"c1"}, SIZE)
    assert "not a readable" in refused.value.params["reason"]
    np.savez(folder / "b.npz", size=np.array([4, 6]))
    with pytest.raises(WorkerProtocol) as refused:
        read_instances(folder / "b.npz", {"c1"}, SIZE)
    assert "missing classes" in refused.value.params["reason"]


def test_the_files_of_a_folder_must_be_for_images_that_were_asked(tmp_path):
    folder = tmp_path / "instances"
    assert check_files(folder, {"a"}) == set()
    write_instances(folder, "a", [], [], [])
    assert check_files(folder, {"a", "b"}) == {"a"}
    write_instances(folder, "z", [], [], [])
    with pytest.raises(WorkerProtocol) as refused:
        check_files(folder, {"a", "b"})
    assert "unexpected file" in refused.value.params["reason"]
    (folder / "z.npz").unlink()
    (folder / "notes.txt").write_text("x")
    with pytest.raises(WorkerProtocol) as refused:
        check_files(folder, {"a"})
    assert "unexpected file" in refused.value.params["reason"]


def test_suppression_keeps_the_best_mask_of_each_class_and_every_other_class():
    first = PredictedMask("c1", block(0, 0, 2, 3), 0.9)
    near = PredictedMask("c1", block(0, 0, 2, 2), 0.8)  # IoU 4/6
    far = PredictedMask("c1", block(2, 4, 2, 2), 0.7)
    other = PredictedMask("c2", block(0, 0, 2, 2), 0.6)
    assert suppress_masks([near, other, far, first], 0.5) == [first, far, other]
    assert suppress_masks([first, near], 0.9) == [first, near]
    assert suppress_masks([], 0.5) == []


def write_regions(folder, name, probs, classes, replace=None):
    folder.mkdir(exist_ok=True)
    arrays = {"classes": np.array(classes, dtype="U8"), "probs": np.asarray(probs, dtype=np.float16)}
    arrays.update(replace or {})
    np.savez(folder / f"{name}.npz", **arrays)
    return folder / f"{name}.npz"


def test_regions_are_read_in_the_order_of_the_job_and_missing_classes_are_zero(tmp_path):
    probs = np.zeros((1, 2, 3))
    probs[0, 0, 0] = 1.0
    path = write_regions(tmp_path / "regions", "a", probs, ["c2"])
    region = read_regions(path, ["c1", "c2", "c3"])
    assert region.classes == ("c1", "c2", "c3")
    assert region.probs.shape == (3, 2, 3)
    assert float(region.probs[1, 0, 0]) == 1.0
    assert float(region.probs[0].max()) == 0.0


@pytest.mark.parametrize(
    "change",
    [
        {"probs": np.full((1, 2, 2), 1.5, dtype=np.float16)},
        {"probs": np.full((1, 2, 2), np.nan, dtype=np.float16)},
        {"probs": np.full((2, 2, 2), 0.5, dtype=np.float16)},
        {"probs": np.full((1, 2), 0.5, dtype=np.float16)},
        {"probs": np.zeros((1, 0, 2), dtype=np.float16)},
        {"probs": np.ones((1, 2, 2), dtype=np.int8)},
        {"classes": np.array(["zz"], dtype="U8")},
        {"classes": np.array(["c1", "c1"], dtype="U8"), "probs": np.zeros((2, 2, 2), dtype=np.float16)},
    ],
)
def test_a_region_file_that_breaks_the_format_is_refused(tmp_path, change):
    path = write_regions(tmp_path / "regions", "a", np.zeros((1, 2, 2)), ["c1"], change)
    with pytest.raises(WorkerProtocol):
        read_regions(path, ["c1"])


def test_a_region_file_over_the_value_cap_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.ml.segmentation.mask_predictions.MAX_REGION_VALUES", 3)
    path = write_regions(tmp_path / "regions", "a", np.zeros((1, 2, 2)), ["c1"])
    with pytest.raises(WorkerProtocol) as refused:
        read_regions(path, ["c1"])
    assert "size outside" in refused.value.params["reason"]


def test_the_class_map_has_the_size_of_the_image_and_the_background_where_no_class_passes():
    probs = np.zeros((2, 2, 2), dtype=np.float16)
    probs[0, :, 0] = 0.9  # class 0 on the left column
    probs[1, :, 1] = 0.8  # class 1 on the right column
    probs[:, 0, :] = 0.0  # the top row is background
    found = region_class_map(RegionProbs(("c1", "c2"), probs), (4, 4))
    assert found.shape == (4, 4)
    assert (found[0] == BACKGROUND).all()
    assert found[3, 0] == 0
    assert found[3, 3] == 1


def test_a_threshold_per_class_decides_which_classes_can_win():
    probs = np.full((2, 2, 2), 0.6, dtype=np.float16)
    probs[1] = 0.7
    region = RegionProbs(("c1", "c2"), probs)
    assert (region_class_map(region, (2, 2)) == 1).all()
    assert (region_class_map(region, (2, 2), {"c2": 0.8}) == 0).all()
    assert (region_class_map(region, (2, 2), {"c1": 0.7, "c2": 0.8}) == BACKGROUND).all()
    assert (region_class_map(region, (2, 2), default_threshold=0.9) == BACKGROUND).all()


def test_the_upsampling_is_bilinear_and_the_same_in_bands(monkeypatch):
    probs = np.zeros((1, 2, 2), dtype=np.float16)
    probs[0, :, 1] = 1.0
    region = RegionProbs(("c1",), probs)
    whole = region_class_map(region, (8, 6), default_threshold=0.5)
    assert (whole[:, :4] == BACKGROUND).all()
    assert (whole[:, 4:] == 0).all()
    monkeypatch.setattr("continuous_learning.ml.segmentation.mask_predictions.BAND_VALUES", 8)
    assert np.array_equal(region_class_map(region, (8, 6), default_threshold=0.5), whole)


def test_a_large_image_with_many_classes_is_stretched_in_bands_with_bounded_memory():
    probs = np.random.default_rng(0).random((8, 32, 32)).astype(np.float16)
    region = RegionProbs(tuple(f"c{number}" for number in range(8)), probs)
    tracemalloc.start()
    found = region_class_map(region, (3000, 2000))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert found.shape == (2000, 3000) and found.max() == 7
    assert peak < 200 * 1024 * 1024  # all the planes at once would be 8 x 6 M floats (192 MB) and more
