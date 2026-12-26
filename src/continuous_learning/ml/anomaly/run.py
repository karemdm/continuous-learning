"""The state of a learning of the anomaly type, and the card and the result it ends with.

The steps of ``ml/anomaly/learn.py`` share one ``AnomalyRun`` instead of passing about thirty locals.
"""

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import LEVELS
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.choice import AnomalyChoice
from continuous_learning.ml.core.finetune_choice import data_fingerprint
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection.card import licence_fields
from continuous_learning.ml.versions.versions import RunLog
from continuous_learning.ml.workers._common import BANK_FILE
from continuous_learning.projects.project_models import Project


@dataclass
class AnomalyRun:
    """What the steps of one learning share: the request first, then what each step finds.

    Attributes:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the learning choice.
        limits: the watchdog times.
        context: the job context.
        consent: whether the person agreed to download the weights.
        log: the run log.
        folder: the run folder.
        started: when the job started (monotonic seconds).
        root: the workspace root.
        project_dir: the project folder.
        project: the project.
        normal: the class id of Normal.
        support: the class of each image a person labelled.
        normal_ids: the images labelled Normal (the bank).
        defects: the class of each image labelled with a defect.
        records: the image records.
        near: the near-duplicate group of each image.
        groups: the physical part of each Normal image.
        left_out: how the Normal images were left out when scoring themselves.
        entries: the label index entry of every image.
        todo: the images nobody labelled.
        component: the worker component spec.
        fitted: what the worker answered to ``fit``.
        out: the folder the worker wrote its files in.
        leave_one_out: the leave-out score of each Normal image.
        vectors: the global embedding of each image.
        scores: the score of each image nobody labelled or labelled with a defect.
        to_predict: the images to suggest for.
        levels: the calibrated levels, with the Likely abnormal level used.
        likely_level: the Likely level used and where it comes from (``ml/measure/likely_target.py``).
        threshold_level: the threshold goal used and where it comes from (``threshold_choice.py``), or None.
        threshold: the score threshold, or None.
        measured_ids: the images kept to measure that the worker scored.
        measured: the measure.
        number: the number of the version.
        target: the folder of the version.
        suggested_ids: the images that get a suggestion.
        defect_classes: the defect classes of the type.
        guesses: the suggestion of each suggested image.
        rejected: the rejected sides of each image.
        counts: how many suggestions are in each level.
    """

    images: Images
    labels: Labels
    python: Path
    project_id: str
    annotation_type: str
    choice: AnomalyChoice
    limits: Limits | None
    context: JobContext
    consent: bool
    log: RunLog
    folder: Path
    started: float = field(default_factory=time.monotonic)
    root: Path = field(init=False)
    project_dir: Path = field(init=False)
    project: Project = field(init=False)
    normal: str = field(init=False)
    support: dict[str, str] = field(init=False)
    normal_ids: list[str] = field(init=False)
    defects: dict[str, str] = field(init=False)
    records: Any = field(init=False)
    near: dict[str, str] = field(init=False)
    groups: dict[str, str] = field(init=False)
    left_out: str = field(init=False)
    entries: Any = field(init=False)
    todo: list[str] = field(init=False)
    component: Any = field(init=False)
    fitted: JsonObject = field(init=False)
    out: Path = field(init=False)
    leave_one_out: dict[str, float] = field(init=False)
    vectors: Any = field(init=False)
    scores: dict[str, float] = field(init=False)
    to_predict: list[str] = field(init=False)
    levels: Any = field(init=False)
    likely_level: JsonObject | None = field(init=False, default=None)
    threshold_level: JsonObject | None = field(init=False, default=None)
    threshold: float | None = field(init=False)
    measured_ids: list[str] = field(init=False)
    measured: JsonObject = field(init=False)
    number: int = field(init=False)
    target: Path = field(init=False)
    suggested_ids: list[str] = field(init=False)
    defect_classes: list[str] = field(init=False)
    guesses: list[tuple[str, Any]] = field(init=False)
    rejected: dict[str, Any] = field(init=False)
    counts: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        """Find the workspace root and the project folder."""
        self.root = self.images.projects.workspace.root
        self.project_dir = self.images.projects.path_of(self.project_id)


def learn_card(run: AnomalyRun) -> JsonObject:
    """Build the immutable card of the version.

    Args:
        run: the state, after the version was measured and its suggestions made.

    Returns:
        The card.
    """
    choice, family, support = run.choice, run.choice.family, run.support
    per_class = {name: int(count) for name, count in sorted(Counter(support.values()).items())}
    threshold = run.threshold
    return {
        "type": run.annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": family.approach,
        "created": utc_now(),
        "job": run.context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
        "artefact": {"kind": "bank", "files": [BANK_FILE], "bytes": (run.target / BANK_FILE).stat().st_size},
        "support": {
            "n": len(support),
            "per_class": per_class,
            "normal": len(run.normal_ids),
            "defect": len(run.defects),
            "fingerprint": data_fingerprint(family.id, str(choice.variant["id"]), support),
        },
        "bank": {
            "normal_images": int(run.fitted.get("normal_images") or 0),
            "grid": run.fitted.get("grid"),
            "foreground_mask": bool(run.fitted.get("foreground_mask")),
            "left_out": run.left_out,
            "groups": len(set(run.groups.values())),
        },
        "levels": run.levels.to_json(),
        "likely_level": run.likely_level,
        "threshold_level": run.threshold_level,
        "normal_above_threshold": sorted(
            image_id
            for image_id, value in run.leave_one_out.items()
            if threshold is not None and value > threshold
        ),
        "suggested": {"n": len(run.guesses), **{level: run.counts.get(level, 0) for level in LEVELS}},
        "rejections": sum(1 for image_id in run.suggested_ids if run.rejected.get(image_id)),
        "measure": run.measured,
        "env": {"device": choice.device},
        **licence_fields(family),
        "seconds": round(time.monotonic() - run.started, 2),
    }


def learn_result(run: AnomalyRun, card: JsonObject, written: int) -> JsonObject:
    """Build the result of a finished learning.

    Args:
        run: the state.
        card: the card of the version.
        written: how many suggestions were written.

    Returns:
        ``{cancelled, model, type, family, support, levels, suggested, measure, seconds}``.
    """
    return {
        "cancelled": False,
        "model": run.number,
        "type": run.annotation_type,
        "family": run.choice.family.id,
        "support": len(run.support),
        "levels": {level: run.counts.get(level, 0) for level in LEVELS},
        "suggested": written,
        "measure": run.measured,
        "seconds": card["seconds"],
    }
