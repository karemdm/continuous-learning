from continuous_learning.ml.curation.review_queue import (
    REVIEW_FILE,
    pending_queue,
    read_queue,
    send_to_queue,
    write_queue,
)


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


class FakeEntry:
    def __init__(self, image_id):
        self.id = image_id


class FakeProjects:
    def __init__(self, folder):
        self.folder = folder

    def path_of(self, project_id):
        return self.folder


class FakeLabels:
    """Images ``a`` and ``c`` wait for an answer to a suggestion."""

    def __init__(self, folder):
        self.projects = FakeProjects(folder)

    def list_images(self, project_id, status, offset, limit, annotation_type, only, suggested):
        return 0, [(FakeEntry(item), None) for item in only if item in {"a", "c"}][:limit]


def test_only_the_pending_images_are_queued_and_the_rest_are_skipped(tmp_path):
    labels = FakeLabels(tmp_path)
    assert send_to_queue(labels, "p", "classification", ["a", "b", "a", "c"]) == (["a", "c"], ["b"])
    assert read_queue(tmp_path) == ["a", "c"]


def test_the_queue_read_back_keeps_only_what_is_still_pending(tmp_path):
    write_queue(tmp_path, ["a", "b", "c"])
    assert pending_queue(FakeLabels(tmp_path), "p", "classification") == ["a", "c"]
