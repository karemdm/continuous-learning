import numpy as np

from continuous_learning.ml.workers._common import normalise, read_lines


def test_read_lines_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert read_lines(path) == [{"a": 1}, {"a": 2}]


def test_normalise_keeps_zero_rows_at_zero():
    result = normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(result, [[0.6, 0.8], [0.0, 0.0]]) and result.dtype == np.float32
