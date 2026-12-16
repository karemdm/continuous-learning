"""Tests of media.store_sweep."""

from continuous_learning.data.media.store_sweep import file_id, unlisted

ONE = "0123456789abcdef"
TWO = "fedcba9876543210"


def test_a_file_counts_only_when_it_is_named_by_an_id_and_a_dot(tmp_path):
    assert file_id(tmp_path / f"{ONE}.jpg") == ONE
    assert file_id(tmp_path / f"{ONE}.webp") == ONE
    for name in (ONE, f"{ONE}x.jpg", "notes.txt", f"{ONE.upper()}.jpg"):
        assert file_id(tmp_path / name) is None


def test_unlisted_gives_the_files_whose_id_is_not_kept(tmp_path):
    for image_id in (ONE, TWO):
        path = tmp_path / image_id[:2] / f"{image_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    (tmp_path / "01" / "readme.txt").write_text("x")
    misplaced = tmp_path / "aa" / f"{ONE}.png"  # under the wrong two digits: not a store file
    misplaced.parent.mkdir()
    misplaced.write_bytes(b"x")
    (tmp_path / "masks").mkdir()
    assert list(unlisted(tmp_path, {TWO})) == [(ONE, tmp_path / "01" / f"{ONE}.png")]
    assert list(unlisted(tmp_path / "missing", set())) == []
