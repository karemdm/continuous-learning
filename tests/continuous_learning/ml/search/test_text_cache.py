from pathlib import Path

import numpy as np

from continuous_learning.ml.search.text_cache import (
    clean_query,
    query_path,
    read_head,
    read_text_vector,
    tower_folder,
    write_text_vector,
)
from continuous_learning.ml.search.towers import default_towers, find_tower


def tower():
    return find_tower(default_towers(), "pe", "vit-s384")


def test_a_text_is_cached_in_lower_case_with_single_spaces():
    assert clean_query("  Scratch   ON the\tpart ") == "scratch on the part"
    assert query_path(Path("w"), tower(), "A  Rose") == query_path(Path("w"), tower(), "a rose")


def test_a_vector_and_the_image_projection_are_kept_and_read_back(tmp_path):
    vector = np.array([0.6, 0.8], dtype=np.float32)
    head = np.eye(2, dtype=np.float32)
    assert read_text_vector(tmp_path, tower(), "rose") is None and read_head(tmp_path, tower()) is None
    write_text_vector(tmp_path, tower(), "Rose", vector, head)
    assert np.array_equal(read_text_vector(tmp_path, tower(), "rose"), vector)
    assert np.array_equal(read_head(tmp_path, tower()), head)
    assert tower_folder(tmp_path, tower()).name == f"pe-vit-s384-{tower().weights.sha256[:8]}"
    assert not list(tower_folder(tmp_path, tower()).glob("*.part*"))


def test_a_damaged_file_counts_as_missing(tmp_path):
    path = query_path(tmp_path, tower(), "rose")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not numpy")
    assert read_text_vector(tmp_path, tower(), "rose") is None
