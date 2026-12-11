from continuous_learning.ml.curation.review_queue import REVIEW_FILE, read_queue, write_queue


def test_the_queue_is_written_in_order_and_an_empty_one_removes_the_file(tmp_path):
    assert read_queue(tmp_path) == []
    write_queue(tmp_path, ["b", "a"])
    assert read_queue(tmp_path) == ["b", "a"]
    write_queue(tmp_path, [])
    assert not (tmp_path / REVIEW_FILE).exists() and read_queue(tmp_path) == []


def test_a_damaged_queue_is_empty(tmp_path):
    write_queue(tmp_path, ["a"])
    (tmp_path / REVIEW_FILE).write_text("{}")
    assert read_queue(tmp_path) == []
