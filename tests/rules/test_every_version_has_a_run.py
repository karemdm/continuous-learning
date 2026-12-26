"""Every version of a type has exactly one run, and a finished run points to a version that exists or existed.

Runs is the history of every learning: a version made before runs were kept gets a run rebuilt from its
card, a training log written before ``seq`` existed gets its number, and nothing is invented for a learning
that left no trace.
"""

from continuous_learning.core.job import DONE
from continuous_learning.ml.versions.models import reserve_number, retired_highest, write_card
from continuous_learning.ml.versions.versions import (
    REBUILT_ORIGIN,
    RunLog,
    list_runs,
    rebuild_runs,
    write_run,
)

TYPE = "classification"


def legacy_workspace(project_dir):
    """Two memory versions (one without its job), a fine-tuned one with its old log, then a new learning."""
    first = reserve_number(project_dir)
    write_card(
        project_dir,
        first,
        {"type": TYPE, "created": "2026-11-01T10:00:00+00:00", "seconds": 4, "job": "j0003"},
    )
    second = reserve_number(project_dir)
    write_card(project_dir, second, {"type": TYPE, "created": "2026-11-02T10:00:00+00:00", "seconds": 2})
    tuned = reserve_number(project_dir)
    card = {"type": TYPE, "created": "2026-11-03T10:00:00+00:00", "approach": "finetune", "job": "j0007"}
    write_card(project_dir, tuned, card)
    write_run(project_dir, "j0007", {"type": TYPE, "state": DONE, "model": tuned, "history": [{"epoch": 1}]})
    newest = reserve_number(project_dir)
    write_card(project_dir, newest, {"type": TYPE, "created": "2026-11-04T10:00:00+00:00", "job": "j0009"})
    RunLog(project_dir, "j0009", {"type": TYPE, "kind": "memory", "state": DONE, "model": newest}).write()
    return [first, second, tuned, newest]


def test_every_version_is_the_model_of_exactly_one_run(tmp_path):
    made = legacy_workspace(tmp_path)
    assert rebuild_runs(tmp_path, TYPE) == 3  # the old log gets its number, two versions get their run
    assert rebuild_runs(tmp_path, TYPE) == 0
    runs = list_runs(tmp_path, TYPE)
    for number in made:
        assert sum(1 for run in runs if run.get("model") == number) == 1, number
    numbers = set(made)
    for run in runs:
        if run["state"] == DONE:
            assert run["model"] in numbers or run["model"] <= retired_highest(tmp_path)
    seqs = [run["seq"] for run in runs]
    assert sorted(seqs) == list(range(1, len(runs) + 1)) and len(set(seqs)) == len(seqs)
    rebuilt = [run for run in runs if run["origin"] == REBUILT_ORIGIN]
    assert {run["job"] for run in rebuilt} == {"j0003", f"m{made[1]}"}
