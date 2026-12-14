import numpy as np

from continuous_learning.ml.workers import _common
from continuous_learning.ml.workers._common import (
    PART,
    counts_in_levels,
    kept_outputs,
    normalise,
    read_lines,
    readable_npz,
    save_npz,
)


def test_read_lines_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert read_lines(path) == [{"a": 1}, {"a": 2}]


def test_normalise_keeps_zero_rows_at_zero():
    result = normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(result, [[0.6, 0.8], [0.0, 0.0]]) and result.dtype == np.float32


def test_only_a_complete_image_or_one_with_an_absent_class_counts_in_the_levels():
    assert counts_in_levels({"complete": True}) and counts_in_levels({"absent": ["cat"]})
    assert not counts_in_levels({"complete": False, "absent": []}) and not counts_in_levels({})


def test_a_file_is_written_whole_under_its_name_and_no_part_file_is_left(tmp_path):
    path = tmp_path / "regions" / "i1.npz"
    save_npz(path, probs=np.ones((1, 2, 2), dtype=np.float16))
    assert [item.name for item in path.parent.iterdir()] == ["i1.npz"] and readable_npz(path)
    with np.load(path) as stored:
        assert stored["probs"].shape == (1, 2, 2)


def test_a_cut_or_broken_file_is_not_readable(tmp_path):
    whole = tmp_path / "whole.npz"
    save_npz(whole, a=np.arange(100))
    cut = tmp_path / "cut.npz"
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    (tmp_path / "broken.npz").write_bytes(b"not a zip")
    assert readable_npz(whole)
    assert not readable_npz(cut) and not readable_npz(tmp_path / "broken.npz")
    assert not readable_npz(tmp_path / "missing.npz")


def test_only_whole_files_of_the_images_asked_for_are_kept(tmp_path):
    folder = tmp_path / "regions"
    for name in ("i1", "i2", "gone"):
        save_npz(folder / f"{name}.npz", a=np.zeros(2))
    (folder / "i3.npz").write_bytes(b"cut")  # the crash came while it was written
    (folder / f"i4.npz{PART}").write_bytes(b"half")
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    assert kept_outputs(folder, ["i1", "i2", "i3", "i4"]) == {"i1", "i2"}
    assert sorted(item.name for item in folder.iterdir()) == ["i1.npz", "i2.npz"]
    assert kept_outputs(tmp_path / "new", ["i1"]) == set() and (tmp_path / "new").is_dir()


def test_normalise_keeps_a_zero_row_and_takes_the_epsilon_of_the_caller():
    rows = np.array([[3.0, 4.0], [0.0, 0.0], [3e-7, 4e-7]])
    assert np.allclose(_common.normalise(rows)[0], [0.6, 0.8]) and _common.normalise(rows).dtype == np.float32
    assert not _common.normalise(rows)[1].any()
    assert np.linalg.norm(_common.normalise(rows, 1e-6)[2]) < 0.6
