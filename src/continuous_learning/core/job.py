"""A job of the queue as the API shows it and as ``queue.json`` keeps it, and the states it goes through.

State of a job: ``queued -> running -> done | failed | cancelled`` (``core/scheduler.py`` moves it).
"""

from dataclasses import dataclass, field

from continuous_learning.core.errors import Params, public_params
from continuous_learning.core.storage import JsonObject

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
UNIT_ITEMS = "items"  # the unit of a job that counts things nobody named (the others: bytes, epochs...)
INTERRUPTED = "interrupted"  # the error of a job the app stopped (or lost) before it could finish
ACTIVE_STATES: tuple[str, ...] = (QUEUED, RUNNING)
FINISHED_STATES: tuple[str, ...] = (DONE, FAILED, CANCELLED)


@dataclass
class Job:
    """A job as the API shows it.

    Attributes:
        id: the id (``j0001``, ...), from a counter of the workspace that never repeats.
        kind: what it does (``import_images``, ...).
        lane: the lane it runs in.
        project: the project it works on, or None.
        state: ``queued``, ``running``, ``done``, ``failed`` or ``cancelled``.
        created: UTC time it was submitted.
        params: what the interface needs to describe it (for example the folder), never secrets.
        done: units of work done.
        total: units of work in all (0 while unknown).
        unit: what the units count: ``items`` (images, files, rows), ``bytes`` (a download) or ``labels`` (the
            classes set after an import). Not stored: a job read again after a restart counts items.
        kept: units of ``done`` an earlier attempt finished (a job that resumed after a restart and did not do
            them again, ``core/restart.py``); 0 when this attempt did all of them.
        phase: the step the job is in (the phase a worker names, or a step of the server: ``download``,
            ``measure``, ``write``, ``suggest``), or None when it does not say; the interface words it.
        started: UTC time it began to run, or None.
        finished: UTC time it ended, or None.
        result: what the job returned, or None.
        error_code: the code of the failure (``failed`` jobs), or None.
        error_params: values for the text of the code.
        eta_seconds: seconds left; only set on a running job after 5 s and 5% of the work, else None. It is
            computed when the job is read and never stored.
        device: the device a heavy job runs on (``cpu``, ``mps``, ``cuda:N``), None for a light job.
        resumed: how many times the job went on after it stopped: the app ended while it ran and it went back
            to the queue (restart.py), or a person resumed it after a cancel or an interruption.
        cancel_requested: a person asked to cancel the running job; it is still ``running`` until it stops.
        crashes: how many times the job was found running after the app ended abruptly (a clean stop does not
            count); only these use up the one crash restart (restart.py). A file written before the counter
            gives ``resumed``, so a job that already used its restart does not get a second one.
        earlier_seconds: seconds the earlier attempts ran before the job went back to the queue; the whole run
            took this and ``finished - started``.
        resumable: the job was cancelled or interrupted and can go on from where it stopped when a person asks
            (``Scheduler.resume``): it has a ``Resume`` and keeps its run folder until then.
        pausable: a cancel keeps what the job did and Resume goes on from there (the interface says Pause);
            False for a job that starts again from the beginning. Only in the copies readers get; not stored.
    """

    id: str
    kind: str
    lane: str
    project: str | None
    state: str
    created: str
    params: Params = field(default_factory=dict)
    done: int = 0
    total: int = 0
    unit: str = UNIT_ITEMS
    kept: int = 0
    phase: str | None = None
    started: str | None = None
    finished: str | None = None
    result: JsonObject | None = None
    error_code: str | None = None
    error_params: Params = field(default_factory=dict)
    eta_seconds: int | None = None
    device: str | None = None
    resumed: int = 0
    cancel_requested: bool = False
    crashes: int = 0
    earlier_seconds: int = 0
    resumable: bool = False
    pausable: bool = False

    def to_json(self) -> JsonObject:
        """Give the shape written to ``queue.json`` (without the ETA).

        Returns:
            The JSON object of the job.
        """
        return {
            "id": self.id,
            "kind": self.kind,
            "lane": self.lane,
            "project": self.project,
            "state": self.state,
            "created": self.created,
            "params": self.params,
            "progress": {
                "done": self.done,
                "total": self.total,
                "unit": self.unit,
                "phase": self.phase,
                "kept": self.kept,
            },
            "started": self.started,
            "finished": self.finished,
            "result": self.result,
            "error_code": self.error_code,
            "error_params": self.error_params,
            "device": self.device,
            "resumed": self.resumed,
            "cancel_requested": self.cancel_requested,
            "crashes": self.crashes,
            "earlier_seconds": self.earlier_seconds,
            "resumable": self.resumable,
        }

    @classmethod
    def from_json(cls, data: JsonObject) -> "Job":
        """Read a job from ``queue.json``.

        Args:
            data: the JSON object of the job.

        Returns:
            The job.

        Raises:
            KeyError: if a required field is missing.
            TypeError: if a field has the wrong type.
            ValueError: if a number is not a number.
        """
        progress = data.get("progress") or {}
        project = data.get("project")
        device = data.get("device")
        phase = progress.get("phase")
        resumed = int(data.get("resumed", 0))
        return cls(
            id=str(data["id"]),
            kind=str(data["kind"]),
            lane=str(data["lane"]),
            project=None if project is None else str(project),
            state=str(data["state"]),
            created=str(data["created"]),
            params=dict(data.get("params") or {}),
            done=int(progress.get("done", 0)),
            total=int(progress.get("total", 0)),
            unit=str(progress.get("unit", UNIT_ITEMS)),
            kept=int(progress.get("kept", 0)),
            phase=None if phase is None else str(phase),
            started=data.get("started"),
            finished=data.get("finished"),
            result=data.get("result"),
            error_code=data.get("error_code"),
            error_params=public_params(str(data.get("error_code")), dict(data.get("error_params") or {})),
            device=None if device is None else str(device),
            resumed=resumed,
            cancel_requested=data.get("cancel_requested") is True,
            crashes=int(data.get("crashes", resumed)),  # before the counter, resumed was it
            earlier_seconds=int(data.get("earlier_seconds", 0)),
            resumable=data.get("resumable") is True,
        )
