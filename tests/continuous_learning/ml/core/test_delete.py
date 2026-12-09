from types import SimpleNamespace

from continuous_learning.ml.core.delete import USING_KINDS, busy_reason, folder_bytes
from continuous_learning.ml.versions.models import (
    next_number,
    numbers,
    reserve_number,
    retire_number,
    retired_highest,
)


def job(kind, state, model, annotation_type="classification"):
    return SimpleNamespace(kind=kind, state=state, params={"type": annotation_type, "model": model})


def scheduler(*jobs):
    return SimpleNamespace(list=lambda project: list(jobs))


def test_a_retired_number_is_never_given_again(tmp_path):
    assert retired_highest(tmp_path) == 0
    assert [reserve_number(tmp_path) for _ in range(3)] == [1, 2, 3]
    retire_number(tmp_path, 3)
    (tmp_path / "models" / "m3").rmdir()
    assert numbers(tmp_path) == [1, 2] and next_number(tmp_path) == 4
    retire_number(tmp_path, 1)  # a smaller number never lowers the highest
    assert retired_highest(tmp_path) == 3 and reserve_number(tmp_path) == 4


def test_a_damaged_retired_file_counts_as_nothing_retired(tmp_path):
    reserve_number(tmp_path)
    (tmp_path / "models" / "retired.json").write_text("not json")
    assert retired_highest(tmp_path) == 0 and next_number(tmp_path) == 2


def test_only_active_jobs_on_that_version_and_type_keep_it(tmp_path):
    queue = scheduler(
        job("ml_predict", "running", 2),
        job("ml_export_model", "queued", 2),
        job("ml_apply_model", "done", 2),  # ended
        job("ml_predict", "running", 3),  # another version
        job("ml_predict", "running", 2, "detection"),  # another type
        job("ml_train", "running", 2),  # a training uses no existing version
    )
    assert busy_reason(queue, "p1", "classification", 2) == "ml_export_model, ml_predict"
    assert busy_reason(queue, "p1", "classification", 4) is None
    assert USING_KINDS == {"ml_predict", "ml_measure", "ml_export_model", "ml_apply_model"}


def test_the_size_of_a_folder_adds_up_its_files_and_a_missing_folder_is_empty(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "one").write_bytes(b"123")
    (tmp_path / "a" / "b" / "two").write_bytes(b"45")
    assert folder_bytes(tmp_path / "a") == 5 and folder_bytes(tmp_path / "none") == 0
