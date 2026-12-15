"""One operation of a family in its worker: the spec, the run folder, the cancel and the caches after it.

The predict, measure, export and bench jobs of every type run the same way: the spec of the chosen family and
variant, the worker in the run folder of the job, the caches brought back under their ceiling once it stopped,
and on a cancel the run folder dropped (unless the job goes on at the next start).
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from continuous_learning.core.scheduler import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.core.finetune_choice import worker_spec
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker


class Chosen(Protocol):
    """What names a run of the worker: a family, one of its variants and the resolved parameters."""

    @property
    def family(self) -> Family:
        """The family."""

    @property
    def variant(self) -> dict[str, Any]:
        """The variant of the manifest (its ``id``)."""

    @property
    def params(self) -> dict[str, Any]:
        """The resolved parameters."""


def operation_spec(
    job_id: str, chosen: Chosen, device: str, op: str, component: JsonObject, inputs: JsonObject
) -> JsonObject:
    """Write the spec of one operation of the chosen family and variant.

    Args:
        job_id: the job.
        chosen: the family, its variant and its parameters (a choice or the source of a derived version).
        device: the device id.
        op: ``fit``, ``predict`` or ``export``.
        component: the networks (``component_spec`` or ``component_specs``).
        inputs: the inputs of the operation.

    Returns:
        The spec (``worker_spec``).
    """
    return worker_spec(
        job_id, chosen.family, str(chosen.variant["id"]), device, op, chosen.params, component, inputs
    )


def run_operation(
    python: Path,
    root: Path,
    spec: JsonObject,
    context: JobContext,
    limits: Limits | None,
    after: Callable[[], object] | None = None,
) -> Path | None:
    """Run one operation in the run folder of the job.

    Args:
        python: the ML Python.
        root: the workspace.
        spec: the spec (``operation_spec``).
        context: the job context.
        limits: the watchdog times.
        after: what to do once the worker stopped, cancelled or not (bring a cache back under its ceiling).

    Returns:
        The run folder (the worker wrote in its ``out``; the caller removes it), or None when the job was
        cancelled: the folder is then dropped, unless the job goes on at the next start.
    """
    folder = run_dir(root, context.job_id)
    outcome = run_worker(python, spec, folder, context, limits)
    if after is not None:
        after()
    if outcome.cancelled:
        drop_run(folder, context)
        return None
    return folder
