"""The request and answer models of the versions of a project: train, predict, export and the runs."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.ml.envs.devices import AUTO
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut
from continuous_learning.web.api.typed_path import TypedPath


class TrainIn(Strict):
    """Body of ``POST .../train``; everything has a default (the family's defaults for the device).

    With no ``family`` the type trains with its default trainer (``family_type.default_trainer``).

    ``consent`` must be true when the pretrained weights are not downloaded yet: the answer is then 409
    ``weights_consent_required`` with the size and the licence to show first.
    """

    family: str | None = None
    variant: str | None = None
    device: str = AUTO
    params: dict[str, Any] = Field(default_factory=dict)
    consent: bool = False


class PredictIn(Strict):
    """Body of ``POST .../predict``: the version (the current one; none takes it) and the device."""

    model: int | None = Field(default=None, ge=1)
    device: str = AUTO


class MeasureIn(Strict):
    """Body of ``POST .../models/{n}/measure``: the device (the version is the one of the path)."""

    device: str = AUTO


class ModelExportIn(Strict):
    """Body of ``POST .../models/{n}/export``: a folder (new or empty, out of the workspace)."""

    folder: TypedPath
    confirmed: bool = False


class RunsOut(BaseModel):
    """Answer of ``GET .../runs``: one page of the learnings, newest first, the total and the next page."""

    runs: list[dict[str, Any]]
    total: int = 0
    next: int | None = None


class RunOut(BaseModel):
    """Answer of ``GET .../runs/{job}``: the row of a run with its history per epoch.

    The keys of the run log (``seq``, ``kind``, ``state``, ``model``...) are kept as they are written.
    """

    model_config = ConfigDict(extra="allow")

    job: str
    epochs: int
    best: Any
    measure: Any
    suggested: Any
    model_exists: bool
    warned: list[dict[str, Any]]
    params_used: dict[str, Any]
    history: list[dict[str, Any]]


class CardOut(BaseModel):
    """Answer of ``GET .../models/{n}``: the card of a version, the run that made it and its warnings.

    The other keys of the card (``family``, ``measure``, ``timing``...) depend on how the version was made
    and are kept as they are written.
    """

    model_config = ConfigDict(extra="allow")

    number: int
    type: str
    warned: list[dict[str, Any]]
    params_used: dict[str, Any]
    run: dict[str, Any] | None


class RoundOut(BaseModel):
    """What a person did with the suggestions of one round (one version)."""

    model: int
    accepted: int
    corrected: int
    reviewed: int
    fraction: float
    strategy: str


class RoundsOut(BaseModel):
    """The rounds of a type with at least one suggestion answered one by one, oldest first."""

    rounds: list[RoundOut]


class CurrentOut(BaseModel):
    """The current version of a type and the job that writes its suggestions (None when there is nothing)."""

    current: int | None
    job: JobOut | None = None


class ClearedRunsOut(BaseModel):
    """Answer of ``DELETE .../runs/deleted``: how many runs left the list."""

    removed: int


class DeletedRunsOut(BaseModel):
    """Answer of ``DELETE .../runs/{job}`` and ``DELETE .../runs/stopped``: runs deleted, bytes freed."""

    removed: int
    freed: int


class ImpactOut(BaseModel):
    """Answer of ``GET .../models/{number}/impact``: what deleting a version takes.

    ``examples`` are the examples it learned from, ``answers`` the answers it kept, ``suggestions`` the images
    that lose a pending suggestion of it, ``current`` whether it is the current version and ``busy`` the kinds
    of the jobs that use it.
    """

    number: int
    examples: int
    answers: int
    suggestions: int
    current: bool
    busy: str | None


class DeletedModelOut(BaseModel):
    """Answer of ``DELETE .../models/{number}``.

    ``deleted`` is the number deleted and ``suggestions`` the images that lost a suggestion of it.
    """

    deleted: int
    suggestions: int
