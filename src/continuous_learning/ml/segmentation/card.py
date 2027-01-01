"""The card and the result of a segmentation training: what a version learned from, its levels and timing."""

import time

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.ml.core.finetune_choice import lines_fingerprint
from continuous_learning.ml.core.review_counts import reviewable_images
from continuous_learning.ml.detection.card import licence_fields, training_fields
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.segmentation.region_baseline import baseline_summary
from continuous_learning.ml.segmentation.state import SegmentRun
from continuous_learning.ml.versions.card_warnings import warning_fields

MASK_RULE = (
    "likely: mask score, threshold calibrated on the validation masks and the support masks scored "
    "leaving each image out, on images marked complete or classes marked absent (Wilson lower bound of the "
    "share of right masks, a mask being right when it matches a reference mask at an overlap of 0.5; "
    "box_levels.score_calibration)"
)
REGION_RULE = (
    "likely: region score, threshold calibrated on the validation regions and the support regions scored "
    "leaving each image out, on images marked complete or classes marked absent (Wilson lower bound of the "
    "share of right regions, one region per class and image, right when its overlap with the reference "
    "pixels of the class is at least 0.5; box_levels.score_calibration)"
)


def level_rule(output: str) -> str:
    """Give the text of the rule of Likely for the output of a version.

    Args:
        output: ``instance_masks`` or ``region_probs``.

    Returns:
        What one calibrated outcome is: a mask for instance masks, a region of a class for regions.
    """
    return REGION_RULE if output == "region_probs" else MASK_RULE


def segment_card(run: SegmentRun) -> JsonObject:
    """Build the immutable card of the version.

    Args:
        run: the state, after the version was measured and its artefact written.

    Returns:
        The card.
    """
    choice, family, support, reading = run.choice, run.choice.family, run.support, run.reading
    counts = support.counts()
    predict_seconds = float(run.result.get("predict_seconds") or 0.0)
    source = run.source
    inherited = (
        None
        if source is None
        else {
            "licences": source.licences,
            "research_only": source.research_only,
        }
    )
    pointer = {} if source is None else {"source": source.pointer()}
    target = run.target
    return {
        "type": run.annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": family.approach,
        "output": reading.output,
        "provides_scores": reading.provides_scores,
        "created": utc_now(),
        "job": run.context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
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
            "rule": level_rule(reading.output),
        },
        "suggested": {
            "n": reviewable_images(run.answers, run.entries, "masks"),
            "masks": sum(run.levels.values()),
            **run.levels,
        },
        "checked": {"images": int(run.checked.get("images", 0)), "found": int(run.checked.get("found", 0))},
        "measure": run.measured.summary,
        **({} if run.baseline is None else {"baseline": baseline_summary(run.baseline.summary)}),
        "artefact": {
            "kind": family.artefact,
            "files": [path.relative_to(target.parent).as_posix() for path in run.files],
            "bytes": sum(path.stat().st_size for path in run.files),
        },
        "env": {"device": choice.device, "python": run.outcome.hello.get("python")},
        "timing": {
            "fit_s": run.result.get("train_seconds"),
            "predict_ms_per_image": round(
                1000.0 * predict_seconds / max(1, len(run.answers) + int(run.checked.get("images", 0))), 2
            ),
            "device": choice.device,
            "seconds": round(time.monotonic() - run.started, 2),
        },
        **training_fields(run.result),
        **warning_fields(run.outcome.warnings),
        **licence_fields(family, inherited),
        **pointer,
    }


def segment_result(run: SegmentRun, card: JsonObject) -> JsonObject:
    """Build the result of a finished training.

    Args:
        run: the state.
        card: the card of the version.

    Returns:
        ``{cancelled, model, type, family, variant, output, counts, measure, levels, checked, seconds}``.
    """
    return {
        "cancelled": False,
        "model": run.number,
        "type": run.annotation_type,
        "family": run.choice.family.id,
        "variant": run.choice.variant["id"],
        "output": run.reading.output,
        "counts": card["counts"],
        "measure": run.measured.summary,
        "levels": run.levels,
        "checked": card["checked"],
        "seconds": card["timing"]["seconds"],
    }
