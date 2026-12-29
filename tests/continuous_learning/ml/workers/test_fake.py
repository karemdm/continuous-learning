import io
import json

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import cancel

from continuous_learning.ml.workers._protocol import Session
from continuous_learning.ml.workers.fake import Family, fake_vector


def test_the_fake_vector_is_deterministic_and_normalised():
    first = fake_vector(b"abc", 40)
    assert first.shape == (40,)
    assert first.dtype == np.float32
    assert np.allclose(first, fake_vector(b"abc", 40))
    assert not np.allclose(first, fake_vector(b"abd", 40))
    assert abs(float(np.linalg.norm(first)) - 1) < 1e-5


def test_self_check_passes_and_reports_progress():
    out = io.StringIO()
    result = Family({"params": {"dim": 8}}).self_check(Session("j1", out))
    assert result == {"ok": True, "dim": 8, "steps": 10, "checks": ["shape", "norm", "determinism"]}
    assert json.loads(out.getvalue().splitlines()[-1])["done"] == 10


def test_self_check_stops_when_cancelled():
    session = Session("j1", io.StringIO())
    cancel(session)
    assert Family({}).self_check(session)["steps"] == 0


def test_embed_writes_a_segment(tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    spec = {"out_dir": str(tmp_path / "out"), "inputs": {"images": [{"id": "a", "path": str(image)}]}}
    result = Family(spec).embed(Session("j1", io.StringIO()))
    assert result == {"embedded": 1, "skipped": []}
    assert np.load(tmp_path / "out" / "seg-000000.npy").shape == (1, 16)


def test_a_bad_dim_fails_at_construction():
    with pytest.raises(ValueError):
        Family({"params": {"dim": "many"}})
