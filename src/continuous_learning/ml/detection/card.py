"""The card and the result of a detection training: what a version learned from, its levels and its timing."""

import time
from collections.abc import Mapping
from typing import Any, Protocol

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.ml.core.finetune_choice import lines_fingerprint
from continuous_learning.ml.core.review_counts import reviewable_images
from continuous_learning.ml.detection.box_levels import LEVEL_RULE
from continuous_learning.ml.detection.state import (
    DetectRun,
    found_checks,
)
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.versions.card_warnings import warning_fields


class Licensed(Protocol):
    """Anything that carries the licence block of a family manifest (a ``Family``, a ``MemoryFamily``)."""

    @property
    def licence(self) -> Mapping[str, Any]:
        """The licence block of the manifest (``code``, ``weights``, ``research_only``)."""
        ...


def licences_of(family: Licensed) -> tuple[list[str], bool]:
    """Give the licences a version carries and whether it is for research only.

    Args:
        family: the family.

    Returns:
        The distinct licences of the code and the weights (``none`` left out) and ``research_only``.
    """
    licence = family.licence
    names = [
        str(licence.get(key)) for key in ("code", "weights") if licence.get(key) not in (None, "", "none")
    ]
    return list(dict.fromkeys(names)), bool(licence.get("research_only"))


def licence_fields(family: Licensed, inherited: Mapping[str, Any] | None = None) -> JsonObject:
    """Give the licences every card records, one rule of every type (labels, boxes, masks, regions, anomaly).

    Args:
        family: the family of the version.
        inherited: what the source of a derived version records (``licences``, ``research_only``); None for a
            version learned from labels.

    Returns:
        ``{licences, research_only}``: the distinct licences of the family, then of the source, and whether
        either is for research only.
    """
    licences, research_only = licences_of(family)
    if inherited is not None:
        licences = list(dict.fromkeys([*licences, *(str(name) for name in inherited.get("licences") or [])]))
        research_only = research_only or bool(inherited.get("research_only"))
    return {"licences": licences, "research_only": research_only}


def training_fields(result: Mapping[str, Any]) -> JsonObject:
    """Give what a card keeps of the epochs of a training, one rule for boxes and masks.

    Args:
        result: the result of the worker (a family that does not train gives no ``history``).

    Returns:
        ``{history, epochs_run, best_epoch, validation}`` of a training, else an empty object.
    """
    if not result.get("history"):
        return {}
    return {key: result.get(key) for key in ("history", "epochs_run", "best_epoch", "validation")}


def detect_card(run: DetectRun) -> JsonObject:
    """Build the immutable card of the version.

    Args:
        run: the state, after the version was measured and its artefact written.

    Returns:
        The card.
    """
    choice, family, support = run.choice, run.choice.family, run.support
    licences = licence_fields(family, None if choice.source is None else choice.source.card)
    counts = support.counts()
    predict_seconds = float(run.result.get("predict_seconds") or 0.0)
    target = run.target
    card: JsonObject = {
        "type": run.annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": family.approach,
        "created": utc_now(),
        "job": run.context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
        "tuned": dict(choice.tuned),
        "warm_start": run.started_from,
        "classes": support.classes,
        "counts": {key: counts[key] for key in ("classes", "support_images", "instances")},
        "support": {
            "n": counts["support_images"],
            "per_class": counts["per_class"],
            "left_out": support.left_out,
            "fingerprint": lines_fingerprint(family.id, str(choice.variant["id"]), support.lines),
        },
        "split": run.split.describe(run.image_classes, run.groups),
        "levels": {
            "likely_from": finite_or_none(run.threshold),
            "likely": run.calibration,
            "rule": LEVEL_RULE,
        },
        "suggested": {
            "n": reviewable_images(run.answers, run.entries, "boxes"),
            "boxes": sum(run.levels.values()),
            **run.levels,
        },
        "checked": {"images": len(run.rechecked), "found": found_checks(run.rechecked, run.entries)},
        "measure": run.measured,
        "artefact": {
            "kind": family.artefact,
            "files": [path.relative_to(target.parent).as_posix() for path in run.files],
            "bytes": sum(path.stat().st_size for path in run.files),
        },
        "env": {"device": choice.device, "python": run.outcome.hello.get("python")},
        "timing": {
            "fit_s": run.result.get("train_seconds"),
            "predict_ms_per_image": round(
                1000.0 * predict_seconds / max(1, len(run.boxes) + len(run.checked)), 2
            ),
            "device": choice.device,
            "seconds": round(time.monotonic() - run.started, 2),
        },
        **training_fields(run.result),
        **warning_fields(run.outcome.warnings),
        **licences,
    }
    if choice.source is not None:
        card["source"] = choice.source.describe()
    return card


def detect_result(run: DetectRun, card: JsonObject) -> JsonObject:
    """Build the result of a finished training.

    Args:
        run: the state.
        card: the card of the version.

    Returns:
        ``{cancelled, model, type, family, variant, counts, measure, levels, checked, seconds}``.
    """
    return {
        "cancelled": False,
        "model": run.number,
        "type": run.annotation_type,
        "family": run.choice.family.id,
        "variant": run.choice.variant["id"],
        "counts": card["counts"],
        "measure": run.measured,
        "levels": run.levels,
        "checked": card["checked"],
        "seconds": card["timing"]["seconds"],
    }
