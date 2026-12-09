import numpy as np
import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.core.groups import GROUPS_FILE, load_groups, near_duplicate_groups, save_groups


def rows(*angles):
    """Unit vectors in the plane at the given angles (cosine between two = cos of the difference)."""
    return np.array([[np.cos(a), np.sin(a), 0.0] for a in angles], dtype=np.float32)


def test_groups_are_connected_components_named_by_their_smallest_id():
    # c-a and a-d are close (cos 0.995), c-d further (cos 0.98): still one group by chaining
    vectors = rows(0.0, 0.1, 1.5, -0.1, 3.0)
    groups = near_duplicate_groups(["c", "a", "z", "d", "b"], vectors, threshold=0.99)
    assert groups == {"c": "a", "a": "a", "d": "a", "z": "z", "b": "b"}


def test_the_threshold_decides_and_blocks_give_the_same_answer():
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((40, 6)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [f"i{n:02d}" for n in range(40)]
    assert near_duplicate_groups(ids, vectors, 0.5) == near_duplicate_groups(ids, vectors, 0.5, block=7)
    alone = near_duplicate_groups(ids, vectors, 1.01)
    assert alone == {image_id: image_id for image_id in ids}
    assert set(near_duplicate_groups(ids, vectors, -1.0).values()) == {"i00"}


def test_the_order_of_the_images_does_not_change_the_groups():
    vectors = rows(0.0, 0.05, 2.0, 2.02)
    first = near_duplicate_groups(["a", "b", "c", "d"], vectors, 0.99)
    second = near_duplicate_groups(["d", "c", "b", "a"], vectors[::-1].copy(), 0.99)
    assert first == second


def test_shapes_must_match():
    with pytest.raises(ValueError):
        near_duplicate_groups(["a"], rows(0.0, 1.0))


def test_groups_are_saved_read_and_summarised(tmp_path):
    assert load_groups(tmp_path) is None
    saved = save_groups(tmp_path, "fp1", 0.95, {"b": "a", "a": "a", "c": "c"})
    read = load_groups(tmp_path)
    assert read == saved
    assert list(read.by_image) == ["a", "b", "c"]
    assert read.summary() == {
        "images": 3,
        "groups": 2,
        "largest": 2,
        "singletons": 1,
        "in_groups": 2,
        "threshold": 0.95,
        "extractor_fp": "fp1",
    }


def test_a_damaged_file_is_reported(tmp_path):
    (tmp_path / GROUPS_FILE).write_text('{"format_version": 1, "groups": []}', encoding="utf-8")
    with pytest.raises(DamagedFile):
        load_groups(tmp_path)
