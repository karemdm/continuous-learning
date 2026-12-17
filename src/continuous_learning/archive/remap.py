"""Give the ids of an imported project new values where they belong to the workspace, not to the project.

Most ids of a project live inside it and are kept as they are: class ids (``c001``), task ids, box and shape
ids, image ids (the hash of the bytes, the same on every computer), and the numbers of versions (``m<N>``),
runs (``seq``) and snapshots (``s<N>``), with ``models/retired.json``, so a number is never given again
(docs/ARCHITECTURE.md 4.1).

Two kinds of id come from counters of the workspace and would collide in another one:

- the **project id** (``p0003``): the import always creates a new project, with the next id of the workspace;
- the **job ids** (``j0012``): every run log is ``models/runs/<job>.json`` and the cards, run logs and
  suggestions name the job that made them (keys ``job`` and ``run``). A new job of the workspace that took the
  same id would write over the imported log, so each job id of the archive is given a new one from the job
  counter, in the order of the old numbers (the runs keep their order), and every ``job`` and ``run`` value
  that names it is changed. ``m<N>`` (a version rebuilt without its job) stays.
"""

import re
from collections.abc import Callable, Iterable

JOB_ID = re.compile(r"^j(\d+)$")
JOB_KEYS = frozenset({"job", "run"})
RUNS_PREFIX = "models/runs/"

# Takes the next number of a counter of the workspace.
NextNumber = Callable[[], int]


def job_ids(data: object, key: str | None = None) -> set[str]:
    """Find the job ids a JSON value names under ``job`` or ``run``.

    Args:
        data: a JSON value.
        key: the key it is stored under, when it is in an object.

    Returns:
        The job ids found (``j<N>``).
    """
    if isinstance(data, str):
        return {data} if key in JOB_KEYS and JOB_ID.match(data) else set()
    found: set[str] = set()
    if isinstance(data, list):
        for item in data:
            found |= job_ids(item, key)
    elif isinstance(data, dict):
        for name, item in data.items():
            found |= job_ids(item, str(name))
    return found


def run_file_job(relative: str) -> str | None:
    """Give the job id a run log is named after.

    Args:
        relative: a path inside the project folder, with ``/``.

    Returns:
        ``j<N>`` for ``models/runs/j<N>.json``, else None.
    """
    if not relative.startswith(RUNS_PREFIX) or not relative.endswith(".json"):
        return None
    stem = relative[len(RUNS_PREFIX) : -len(".json")]
    return stem if JOB_ID.match(stem) else None


class JobRemap:
    """The new job id of each job id of an archive.

    Attributes:
        mapping: old id to new id.
    """

    def __init__(self, old_ids: Iterable[str], next_number: NextNumber) -> None:
        ordered = sorted(set(old_ids), key=lambda job: int(job[1:]))
        self.mapping = {old: f"j{next_number():04d}" for old in ordered}

    def value(self, data: object, key: str | None = None) -> object:
        """Change the job ids named under ``job`` or ``run`` in a JSON value.

        Args:
            data: a JSON value.
            key: the key it is stored under, when it is in an object.

        Returns:
            A copy with the new ids.
        """
        if isinstance(data, str):
            return self.mapping.get(data, data) if key in JOB_KEYS else data
        if isinstance(data, list):
            return [self.value(item, key) for item in data]
        if isinstance(data, dict):
            return {name: self.value(item, str(name)) for name, item in data.items()}
        return data

    def relative(self, relative: str) -> str:
        """Rename a run log after the new id of its job.

        Args:
            relative: a path inside the project folder, with ``/``.

        Returns:
            The path, with the new id for a run log.
        """
        job = run_file_job(relative)
        if job is None or job not in self.mapping:
            return relative
        return f"{RUNS_PREFIX}{self.mapping[job]}.json"
