"""The state of a training job that finds objects: what its steps share while they run.

A training of boxes or regions reads its examples, splits them, writes the inputs of the worker, runs it,
calibrates the levels, measures and writes a version. The steps read and write one ``TrainRun`` instead of
passing about twenty locals; each family adds the few fields of its own in a subclass.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.scheduler import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.runner import Limits, Outcome
from continuous_learning.ml.core.split import Split
from continuous_learning.ml.detection.box_data import BoxSupport
from continuous_learning.ml.detection.detect_choice import DetectChoice
from continuous_learning.ml.detection.finetune import EpochLog


@dataclass
class TrainRun:
    """What the steps of one training share: the request first, then what each step finds.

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
        main: the main class of each image.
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
    choice: DetectChoice
    limits: Limits | None
    context: JobContext
    consent: bool
    origin: str
    started: float = field(default_factory=time.monotonic)
    root: Path = field(init=False)
    project_dir: Path = field(init=False)
    support: BoxSupport = field(init=False)
    by_image: dict[str, JsonObject] = field(init=False)
    groups: dict[str, str] = field(init=False)
    main: dict[str, str] = field(init=False)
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
