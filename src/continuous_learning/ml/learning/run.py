"""The state of a learning of a type of the whole image, and the card and the result it ends with.

The steps of ``ml/learning/learn.py`` share one ``LearnRun`` instead of passing about twenty locals.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.detection.card import licence_fields
from continuous_learning.ml.embeddings.embed import Extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.heads import DONT_KNOW, LEVELS, Model, Predictions
from continuous_learning.ml.embeddings.multi_head import MultiModel
from continuous_learning.ml.learning.memory_family import MEMORY, MemoryFamily
from continuous_learning.ml.versions.models import HEAD_FILE
from continuous_learning.ml.versions.versions import RunLog

EVERYTHING = 10**9
READING = "reading"  # the steps of a learning from examples, written in its run log as ``step``
LEARNING = "learning"
MEASURING = "measuring"
WRITING = "writing"


@dataclass
class LearnRun:
    """What the steps of one learning share: the request first, then what each step finds.

    Attributes:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        extractor: the extractor whose embeddings are used.
        head: ``auto``, ``prototype``, ``ridge`` or ``knn``.
        family: the family the card names.
        context: the job context.
        log: the run log of the learning.
        started: when the job started (monotonic seconds).
        project_dir: the project folder.
        store: the embeddings of the extractor.
        support: the class of each image a person labelled.
        support_ids: the labelled images that are embedded.
        vectors: their embeddings.
        support_classes: their classes.
        counts: how many examples each class has.
        model: the fitted head.
        entries: the label index entry of every image.
        ids: the images nobody labelled that are embedded.
        targets: their embeddings.
        predictions: what the head answers for them.
        by_image: the near-duplicate group of each image.
        likely_level: the Likely level used and where it comes from (``ml/measure/likely_target.py``).
        measured: the measure.
        number: the number of the version.
        guesses: the suggestion of each image.
        shown: how many suggestions a person can review (the images kept to measure are left out: Label hides
            their suggestions).
        levels: how many of those are in each level, as a person will see them.
        rejections: how many images have a suggestion that skips a rejected class.
        support_fp: the fingerprint of the examples.
        head_file: the file of the head of the version.
        multi: the head of a project with several classes per image (``learn_multi.py``), else None.
    """

    images: Images
    labels: Labels
    project_id: str
    annotation_type: str
    extractor: Extractor
    head: str
    family: MemoryFamily
    context: JobContext
    log: RunLog
    started: float = field(default_factory=time.monotonic)
    project_dir: Path = field(init=False)
    store: EmbeddingStore = field(init=False)
    support: dict[str, str] = field(init=False)
    support_ids: list[str] = field(init=False)
    vectors: np.ndarray = field(init=False)
    support_classes: list[str] = field(init=False)
    counts: dict[str, int] = field(init=False)
    model: Model = field(init=False)
    entries: Any = field(init=False)
    ids: list[str] = field(init=False)
    targets: np.ndarray = field(init=False)
    predictions: Predictions = field(init=False)
    by_image: dict[str, str] = field(init=False)
    likely_level: JsonObject | None = field(init=False, default=None)
    measured: JsonObject = field(init=False)
    number: int = field(init=False)
    guesses: list[tuple[str, Any]] = field(init=False)
    shown: int = field(init=False)
    levels: dict[str, int] = field(init=False)
    rejections: int = field(init=False)
    support_fp: str = field(init=False)
    head_file: Path = field(init=False)
    multi: MultiModel | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Find the project folder and the embeddings of the extractor."""
        self.project_dir = self.images.projects.path_of(self.project_id)
        self.store = EmbeddingStore(self.images.projects.workspace.root, self.extractor.fingerprint)


def learn_card(run: LearnRun) -> JsonObject:
    """Build the immutable card of the version.

    Args:
        run: the state, after the suggestions were made and the head written.

    Returns:
        The card.
    """
    extractor, family = run.extractor, run.family
    counts = run.counts
    per_class = {name: int(counts.get(name, 0)) for name in sorted(counts)}
    return {
        "type": run.annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": MEMORY,
        "artefact": {"kind": "head", "files": [HEAD_FILE], "bytes": run.head_file.stat().st_size},
        "created": utc_now(),
        "job": run.context.job_id,
        "extractor": {
            "fingerprint": extractor.fingerprint,
            "component": extractor.component.id,
            "variant": extractor.variant.id,
            "size": extractor.size,
            "views": extractor.views,
        },
        "head": (run.model if run.multi is None else run.multi).describe(),
        "likely_level": run.likely_level,
        "support": {"n": len(run.support_ids), "per_class": per_class, "fingerprint": run.support_fp},
        "suggested": {"n": run.shown, **{level: run.levels.get(level, 0) for level in LEVELS}},
        "rejections": run.rejections,
        "measure": run.measured,
        "seconds": round(time.monotonic() - run.started, 2),
        # a family built without its manifest leaves the licences out: the archive then reads the catalogue
        **(licence_fields(family) if family.licence else {}),
    }


def learn_result(run: LearnRun, card: JsonObject, written: int) -> JsonObject:
    """Build the result of a finished learning.

    Args:
        run: the state.
        card: the card of the version.
        written: how many suggestions were written.

    Returns:
        What ``run_learn`` returns.
    """
    return {
        "cancelled": False,
        "model": run.number,
        "type": run.annotation_type,
        "family": run.family.id,
        "head": (run.model if run.multi is None else run.multi).head,
        "support": len(run.support_ids),
        "per_class": card["support"]["per_class"],
        "suggested": written,
        "levels": {level: run.levels.get(level, 0) for level in LEVELS},
        "dont_know": run.levels.get(DONT_KNOW, 0),
        "measure": run.measured,
        "extractor_fp": run.extractor.fingerprint,
        "seconds": round(time.monotonic() - run.started, 2),
    }
