import numpy as np
import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.curation.findings import FINDINGS_FILE, read_findings, write_findings


def test_a_project_without_findings_reads_none(tmp_path):
    assert read_findings(tmp_path) is None


def test_the_findings_are_written_from_the_groups_and_read_back(tmp_path):
    vectors = np.array([[1, 0, 0], [1, 0.01, 0], [1, 0.4, 0]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    by_image = {"a": "a", "b": "a", "c": "c"}
    written = write_findings(tmp_path, "fp1", 0.95, ["a", "b", "c"], vectors, by_image)
    assert read_findings(tmp_path) == written
    assert written.duplicates == [["a", "b"]] and written.similar == [["a", "b", "c"]]
    assert (written.threshold, written.similar_threshold, written.similar_skipped) == (0.95, 0.9, 0)


def test_a_file_with_a_wrong_shape_is_damaged(tmp_path):
    write_findings(tmp_path, "fp1", 0.95, [], np.zeros((0, 0), dtype=np.float32), {})
    (tmp_path / FINDINGS_FILE).write_text('{"format_version": 1, "extractor_fp": "x"}')
    with pytest.raises(DamagedFile):
        read_findings(tmp_path)
