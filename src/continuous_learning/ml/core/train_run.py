"""The shared parts of a training job: its job kinds, its run log and the state its steps share.

``TRAIN``, ``PREDICT`` and ``MEASURE`` are the job kinds of every family that trains a version. ``start_log``
opens the run log of a training and ``EpochLog`` keeps its history per epoch.

A training of classes, boxes or regions reads its examples, splits them, writes the inputs of the worker,
runs it, calibrates the levels, measures and writes a version. The steps read and write one ``TrainRun``
instead of passing about twenty locals; each kind of training adds the few fields of its own in a subclass
and names the type of its choice and of its support.
"""

import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.groups import measure_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.core.protocol import EPOCH, PROGRESS, WARNING, Message
from continuous_learning.ml.core.runner import Limits, Outcome
from continuous_learning.ml.core.split import Split
from continuous_learning.ml.versions.versions import FINETUNE_RUN, RunLog

TRAIN = "ml_train"

PREDICT = "ml_predict"

MEASURE = "ml_measure"


def settings_text(params: Mapping[str, Any]) -> str:
    """Write the settings of a training as one text, equal for equal settings (what a job's params may hold).

    Args:
        params: the resolved parameters of the training.

    Returns:
        The settings as JSON with sorted keys.
    """
    return json.dumps(params, sort_keys=True, default=str)


class ChoiceLike(Protocol):
    """What a training choice gives its run log: the family, the variant, the device and the parameters."""

    @property
    def family(self) -> Family:
        """The family."""
        ...

    @property
    def variant(self) -> Mapping[str, Any]:
        """The variant of the family."""
        ...

    @property
    def device(self) -> str:
        """The device."""
        ...

    @property
    def params(self) -> Mapping[str, Any]:
        """The parameters."""
        ...


def load_groups_by_image(project_dir: Path) -> dict[str, str]:
    """Read the group of each image of a project: its near-duplicate group, joined with its video.

    Args:
        project_dir: the project folder.

    Returns:
        The group of each image (``data/groups.measure_groups``); empty when the project has not looked for
        near-duplicates and has no frame of a video.
    """
    return measure_groups(project_dir)


def lines_by_image(lines: Iterable[JsonObject]) -> dict[str, JsonObject]:
    """Index the support lines of a training by their image.

    Args:
        lines: the support lines, each with an ``image_id``.

    Returns:
        The line of each image, by the text of its id.
    """
    return {str(line["image_id"]): line for line in lines}


def later_or_same(logged: object, epoch: object) -> bool:
    """Tell whether a logged epoch is the one a new ``epoch`` line names or a later one.

    Args:
        logged: the epoch of a row of the history.
        epoch: the epoch of the new line.

    Returns:
        True when both are numbers and ``logged`` is not before ``epoch``.
    """
    numbers = (int, float)
    return isinstance(logged, numbers) and isinstance(epoch, numbers) and logged >= epoch


EPOCHS_EXTENDED = "epochs_extended"  # the warning of a training that runs more epochs than asked
TRAIN_PHASE = "train"  # the phase of the batches of an epoch
KEPT_EPOCHS = "kept_epochs"  # the field of the run log: the epochs a training that resumed went on from


class EpochLog(RunLog):
    """Keeps the history of a training and rewrites its run log at each ``epoch`` line.

    An ``epoch`` line replaces the rows of that epoch and the later ones, so a training that resumes (from
    its last checkpoint, or from the start) never logs an epoch twice. A training that resumes keeps the
    epochs of its earlier attempt until its first batch tells how many it went on from (``keep_resumed``).

    Args:
        project_dir: the project folder.
        job_id: the job.
        run: the run log so far.
        context: the job context, told the epochs a training that resumed went on from; None tells nobody.
    """

    def __init__(
        self, project_dir: Path, job_id: str, run: JsonObject, context: JobContext | None = None
    ) -> None:
        super().__init__(project_dir, job_id, run)
        self.context = context
        self.resuming = bool(self.history)  # epochs of an earlier attempt, not yet matched with the new one

    def __call__(self, message: Message) -> None:
        """Record an ``epoch`` line, and the epochs a training lengthened to its minimum of steps will run.

        The ``epochs_extended`` warning comes before the first epoch, so the log tells at once that more
        epochs run than asked; the first batch of a training that resumes tells the epochs it kept; other
        lines are ignored.

        Args:
            message: a protocol line.
        """
        if message.type == PROGRESS and self.resuming and message.fields["phase"] == TRAIN_PHASE:
            self.keep_resumed(message.fields)
        if message.type == WARNING and message.fields["code"] == EPOCHS_EXTENDED:
            self.write(epochs=int(message.fields["params"].get("epochs", 0)))
        if message.type != EPOCH:
            return
        epoch = message.fields["epoch"]
        self.history = [row for row in self.history if not later_or_same(row.get("epoch"), epoch)]
        self.history.append({"epoch": epoch, **message.fields["metrics"]})
        self.write(epochs=message.fields["epochs"])

    def keep_resumed(self, fields: Mapping[str, Any]) -> None:
        """Keep, of the epochs an earlier attempt logged, those the training went on from.

        The first batch of the training counts the batches of the epochs its checkpoint kept (``kept``, out
        of ``total`` for all the epochs): the rows of the later epochs go, and all of them when it started
        again from the first epoch. The log says how many it kept (``kept_epochs``), so the Runs screen tells
        it went on from where it stopped, and the job says it with the epochs of the whole training (its
        params ``kept_epochs`` and ``run_epochs``), which can be more than the epochs asked.

        Args:
            fields: the fields of the ``progress`` line.
        """
        self.resuming = False
        kept, total = fields.get("kept"), int(fields["total"])
        epochs = self.run.get("epochs") or (self.run.get("params") or {}).get("epochs")
        if not isinstance(kept, int) or kept <= 0:
            done = 0
        elif isinstance(epochs, int) and epochs > 0 and total > 0:
            done = kept * epochs // total
        else:
            done = len(self.history)
        self.history = [row for row in self.history if not later_or_same(row.get("epoch"), done + 1)]
        self.write(**{KEPT_EPOCHS: done})
        if self.context is not None and isinstance(epochs, int) and epochs > 0:
            self.context.describe(kept_epochs=done, run_epochs=epochs)

    def tell_kept(self, context: JobContext) -> None:
        """Report, for a training a person paused, the epochs it kept out of all of them.

        The last progress of the worker counts the batches; a paused job shows its last progress as what it
        kept, so it is replaced by the epochs of the whole training. A job the app sends back to the queue, or
        one that keeps nothing, reports nothing.

        Args:
            context: the job context.
        """
        if not context.keeps_files() or context.resumes_later():
            return
        epochs = self.run.get("epochs") or (self.run.get("params") or {}).get("epochs")
        if isinstance(epochs, int) and epochs > 0:
            context.progress(min(len(self.history), epochs), epochs, "epochs", "train")


def start_log(
    project_dir: Path,
    job_id: str,
    annotation_type: str,
    choice: ChoiceLike,
    described: JsonObject,
    support: JsonObject,
    extra: JsonObject | None = None,
    context: JobContext | None = None,
) -> EpochLog:
    """Open the run log of a training: who learns, from what, on which device; its state is ``running``.

    Args:
        project_dir: the project folder.
        job_id: the job.
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters.
        described: the split, as ``Split.describe`` gives it.
        support: how many images (and objects) the training learns from.
        extra: other fields of the log (``origin`` and ``step`` of a training of boxes or regions).
        context: the job context, which the log tells the epochs a training that resumed went on from.

    Returns:
        The log, already written.
    """
    log = EpochLog(
        project_dir,
        job_id,
        {
            "type": annotation_type,
            "kind": FINETUNE_RUN,
            "family": choice.family.id,
            "variant": choice.variant["id"],
            "device": choice.device,
            "params": choice.params,
            "state": "running",
            "started": utc_now(),
            "split": described,
            "support": support,
            "model": None,
            **(extra or {}),
        },
        context,
    )
    log.write()
    return log


@dataclass
class TrainRun[ChoiceT, SupportT]:
    """What the steps of one training share: the request first, then what each step finds.

    ``ChoiceT`` is the type of the training choice and ``SupportT`` the type of the examples it learns from.

    Attributes:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters (a step may replace it with the tuned levels).
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights of the components.
        origin: ``train`` or ``auto``; it goes in the run log.
        started: when the job started (monotonic seconds).
        root: the workspace root.
        project_dir: the project folder.
        support: the examples it learns from.
        by_image: the support line of each image.
        groups: the near-duplicate group of each image.
        image_classes: the classes each image holds.
        split: the train and validation images.
        log: the run log.
        folder: the run folder of the worker.
        entries: the label entries of the type.
        targets: the images to write suggestions for.
        trained_on: the dataset view of the training images.
        validation: the dataset view of the validation images.
        inputs: the inputs of the worker.
        spec: the worker spec.
        outcome: how the worker ended.
        result: what the worker answered.
        out: the folder the worker wrote its files in.
        threshold: the score from which an answer is Likely.
        calibration: how that threshold was calibrated.
        number: the number of the version.
        answers: the answers it writes.
        measured: its measure on the reference.
        files: the files of its artefact.
    """

    images: Images
    labels: Labels
    python: Path
    project_id: str
    annotation_type: str
    choice: ChoiceT
    limits: Limits | None
    context: JobContext
    consent: bool
    origin: str
    started: float = field(default_factory=time.monotonic)
    root: Path = field(init=False)
    project_dir: Path = field(init=False)
    support: SupportT = field(init=False)
    by_image: dict[str, JsonObject] = field(init=False)
    groups: dict[str, str] = field(init=False)
    image_classes: dict[str, tuple[str, ...]] = field(init=False)
    split: Split = field(init=False)
    log: EpochLog = field(init=False)
    folder: Path = field(init=False)
    entries: Any = field(init=False)
    targets: list[str] = field(init=False)
    trained_on: list[JsonObject] = field(init=False)
    validation: list[JsonObject] = field(init=False)
    inputs: JsonObject = field(init=False)
    spec: Any = field(init=False)
    outcome: Outcome = field(init=False)
    result: JsonObject = field(init=False)
    out: Path = field(init=False)
    threshold: float = field(init=False)
    calibration: dict[str, Any] = field(init=False)
    number: int = field(init=False)
    answers: dict[str, JsonObject] = field(init=False)
    measured: Any = field(init=False)
    files: list[Path] = field(init=False)

    def __post_init__(self) -> None:
        """Find the workspace root and the project folder."""
        self.root = self.images.projects.workspace.root
        self.project_dir = self.images.projects.path_of(self.project_id)
