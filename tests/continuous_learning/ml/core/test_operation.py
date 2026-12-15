"""Tests of core.operation."""

from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.core import operation
from continuous_learning.ml.core.operation import operation_spec, run_operation
from continuous_learning.ml.core.runner import Outcome


def fake_family() -> SimpleNamespace:
    """Give a family with what a spec names.

    Returns:
        The family.
    """
    return SimpleNamespace(id="fam", version="1", worker=Path("worker.py"))


def fake_context(resumes: bool) -> SimpleNamespace:
    """Give a job context.

    Args:
        resumes: whether the job goes on at the next start.

    Returns:
        The context.
    """
    return SimpleNamespace(job_id="j0001", resumes_later=lambda: resumes)


def test_the_spec_names_the_family_its_variant_and_the_operation():
    chosen = SimpleNamespace(family=fake_family(), variant={"id": "small"}, params={"epochs": 2})
    spec = operation_spec("j0001", chosen, "cpu", "predict", {"id": "net"}, {"classes": ["a"]})
    assert (spec["job"], spec["family"], spec["variant"], spec["device"], spec["op"]) == (
        "j0001",
        "fam",
        "small",
        "cpu",
        "predict",
    )
    assert spec["params"] == {"epochs": 2} and spec["inputs"] == {"classes": ["a"]}


def test_a_finished_run_gives_its_folder_and_a_cancelled_one_is_dropped(tmp_path, monkeypatch):
    calls: list[str] = []
    for cancelled, resumes, expected in ((False, False, True), (True, False, False), (True, True, True)):
        folder = tmp_path / "runs" / "j0001"
        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(operation, "run_worker", lambda *_a, c=cancelled: Outcome({}, c))
        got = run_operation(Path("py"), tmp_path, {}, fake_context(resumes), None, lambda: calls.append("x"))
        assert (got == folder) is (not cancelled) and folder.exists() is expected
    assert calls == ["x", "x", "x"]  # the caches are seen to after every run, cancelled or not
