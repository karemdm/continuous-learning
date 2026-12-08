import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.detection.box_order import box_order, image_vector, one_per_group, vectors_of
from continuous_learning.ml.embeddings.ranking import VARIETY


def write_regions(cache, image_id, *rows):
    cache.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(rows, dtype=np.float16).reshape(-1, 3)
    np.savez(cache / f"{image_id}.npz", boxes=np.zeros((len(vectors), 4), np.float32), vectors=vectors)


def test_the_vector_of_an_image_is_the_normalised_mean_of_its_regions(tmp_path):
    write_regions(tmp_path, "a", (2.0, 0.0, 0.0), (0.0, 2.0, 0.0))
    write_regions(tmp_path, "empty")
    vector = image_vector(tmp_path, "a")
    assert np.allclose(vector, [2**-0.5, 2**-0.5, 0.0], atol=1e-3)
    assert image_vector(tmp_path, "empty") is None and image_vector(tmp_path, "missing") is None
    ids, vectors = vectors_of(tmp_path, ["missing", "a", "empty"])
    assert ids == ["a"] and vectors.shape == (1, 3)
    assert vectors_of(tmp_path, ["missing"])[1].shape == (0, 0)


def test_only_the_first_image_of_a_group_keeps_its_place():
    order = one_per_group(["a", "b", "c", "d"], {"a": "g1", "b": "g1", "c": "g2"})
    assert order == ["a", "c", "d", "b"]


def test_the_order_goes_farthest_from_the_examples_and_leaves_out_the_images_kept_to_measure(tmp_path):
    write_regions(tmp_path, "s", (1.0, 0.0, 0.0))
    write_regions(tmp_path, "near", (0.95, 0.05, 0.0))
    write_regions(tmp_path, "far", (0.0, 0.0, 1.0))
    write_regions(tmp_path, "middle", (0.6, 0.6, 0.0))
    write_regions(tmp_path, "kept", (0.0, 1.0, 0.0))
    entries = {"kept": LabelEntry("kept", 0, None, None, reference="box")}
    order = box_order(tmp_path, ["near", "far", "kept", "middle", "unread"], ["s"], entries, {})
    assert [image_id for image_id, _ in order] == ["far", "middle", "near"]
    assert {reason for _, reason in order} == {VARIETY}
    assert box_order(tmp_path, ["unread"], ["s"], {}, {}) == []


def test_without_examples_the_order_still_has_every_image_once(tmp_path):
    for name, row in (("a", (1.0, 0.0, 0.0)), ("b", (0.0, 1.0, 0.0)), ("c", (0.9, 0.1, 0.0))):
        write_regions(tmp_path, name, row)
    order = box_order(tmp_path, ["a", "b", "c"], ["no-regions"], {}, {"c": "g", "a": "g"})
    assert sorted(image_id for image_id, _ in order) == ["a", "b", "c"]
    names = [image_id for image_id, _ in order]
    assert names.index("b") < max(names.index("a"), names.index("c"))
