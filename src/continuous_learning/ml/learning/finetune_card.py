"""The card of a version a fine-tuning trained: what it learned from, its calibration and its timing."""

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.classes.review import LEVELS
from continuous_learning.ml.core.finetune_choice import FINETUNE, WEIGHTS_FILE, Choice, data_fingerprint
from continuous_learning.ml.core.finetune_data import LEVEL_RULE
from continuous_learning.ml.core.split import Split, one_class
from continuous_learning.ml.detection.card import licence_fields
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.versions.card_warnings import warning_fields


def _component_of(choice: Choice) -> JsonObject:
    """The component of a card: its id, variant and model, and the weights it starts from.

    Args:
        choice: the family, variant, device and parameters.

    Returns:
        ``{id, variant, model, weights, licence_verified}``; ``weights`` is None when the variant has none.
    """
    weights_info = choice.component_variant.weights
    return {
        "id": choice.component.id,
        "variant": choice.component_variant.id,
        "model": choice.component_variant.model,
        "weights": None
        if weights_info is None
        else {
            "repo": weights_info.repo,
            "revision": weights_info.revision,
            "sha256": weights_info.sha256,
            "licence": weights_info.licence,
        },
        "licence_verified": bool(choice.component.licence.get("verified")),
    }


def train_card(
    *,
    annotation_type: str,
    choice: Choice,
    job_id: str,
    started: float,
    support: dict[str, str],
    left_out: Mapping[str, int],
    classes: Sequence[str],
    split: Split,
    groups: Mapping[str, str],
    result: JsonObject,
    python: object,
    threshold: float,
    calibration: Mapping[str, object],
    likely_level: JsonObject,
    answers: Mapping[str, JsonObject],
    levels: Mapping[str, int],
    measured: JsonObject,
    target: Path,
    warnings: Sequence[JsonObject],
) -> JsonObject:
    """Build the card of a version a fine-tuning trained.

    Args:
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters.
        job_id: the job that trained it.
        started: when the job started (monotonic seconds).
        support: the class of each image it learned from.
        left_out: the examples left out, by reason.
        classes: the classes it learned.
        split: the train and validation images.
        groups: the near-duplicate group of each image.
        result: what the worker answered.
        python: the Python the worker ran on.
        threshold: the margin from which an answer is Likely.
        calibration: how that threshold was calibrated.
        likely_level: the Likely level used and where it comes from (``ml/measure/likely_target.py``).
        answers: the answers Label shows (the images kept to measure left out).
        levels: how many answers are in each level.
        measured: its measure on the images kept to measure.
        target: the weights file.
        warnings: the warnings of the worker (``Outcome.warnings``).

    Returns:
        The card (``version_card`` reads it back).
    """
    family = choice.family
    card: JsonObject = {
        "type": annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": FINETUNE,
        "created": utc_now(),
        "job": job_id,
        "variant": choice.variant["id"],
        "component": _component_of(choice),
        "params": choice.params,
        "classes": classes,
        "support": {
            "n": len(support),
            "per_class": dict(sorted(Counter(support.values()).items())),
            "left_out": left_out,
            "fingerprint": data_fingerprint(family.id, str(choice.variant["id"]), support),
        },
        "split": split.describe(one_class(support), groups),
        "history": result.get("history", []),
        "epochs_run": result.get("epochs_run"),
        "best_epoch": result.get("best_epoch"),
        "validation": result.get("validation"),
        "head": {"margin_threshold": finite_or_none(threshold), "likely": calibration, "rule": LEVEL_RULE},
        "likely_level": likely_level,
        "suggested": {"n": len(answers), **{level: levels.get(level, 0) for level in LEVELS}},
        "measure": measured,
        "artefact": {"kind": "weights", "file": WEIGHTS_FILE, "bytes": target.stat().st_size},
        "env": {
            "device": choice.device,
            "python": python,
            "torch": result.get("torch"),
            "timm": result.get("timm"),
        },
        "timing": {
            "train_seconds": result.get("train_seconds"),
            "predict_seconds": result.get("predict_seconds"),
            "seconds": round(time.monotonic() - started, 2),
        },
        **warning_fields(warnings),
        **licence_fields(family),
    }
    return card


def train_result(
    number: int,
    annotation_type: str,
    choice: Choice,
    result: JsonObject,
    measured: JsonObject,
    levels: Mapping[str, int],
    card: JsonObject,
) -> JsonObject:
    """Build what the training job returns to the scheduler.

    Args:
        number: the number of the new version.
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters.
        result: what the worker answered.
        measured: the measure of the version.
        levels: how many answers are in each level.
        card: the card of the version.

    Returns:
        ``{cancelled, model, type, family, variant, epochs_run, best_epoch, validation, measure, levels,
        seconds}``.
    """
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": choice.family.id,
        "variant": choice.variant["id"],
        "epochs_run": result.get("epochs_run"),
        "best_epoch": result.get("best_epoch"),
        "validation": result.get("validation"),
        "measure": measured,
        "levels": {level: levels.get(level, 0) for level in LEVELS},
        "seconds": card["timing"]["seconds"],
    }
