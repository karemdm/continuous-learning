"""The checks of a segmentation version: the images marked as having no object, predicted again.

After a Learn, a version also predicts the images a person marked as having no object (complete with no
shape, or a class marked "not here"; ``ml/detection/state.to_check``), as detection does. The guesses that
contradict the mark (``contradicting_masks``) become suggestions with ``check: true``
(``Labels.suggest_mask_checks_many``) while the version writes suggestions (the live loop), under the same
rule and with the same levels as the suggestions; the label does not change until a person answers them.
They are not part of ``answers.json`` and the card only counts them (``checked``). The files are read one
image at a time, as the suggestions are.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import contradicting_masks
from continuous_learning.ml.segmentation.state import Reading, guesses_of

__all__ = ["check_marked"]


def check_marked(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    reading: Reading,
    folder: Path,
    checks: Sequence[str],
    entries: Mapping[str, LabelEntry | None],
    threshold: float,
    number: int,
    run: str,
    live: bool,
) -> JsonObject:
    """Read the predictions on the images marked as having no object and flag the ones they contradict.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        reading: the output and thresholds of the job.
        folder: the folder of the predictions, already checked against the images the worker was asked for
            (``write_answers_and_suggestions``).
        checks: the images marked as having no object that the worker was asked to predict.
        entries: image id to label index entry, as the job read them.
        threshold: the score from which a guess is Likely.
        number: the version.
        run: the job that predicted.
        live: True when the version may write suggestions.

    Returns:
        ``{images, found}``: the images to check that have a prediction, and those where the version found a
        mask or a region that contradicts the mark.

    Raises:
        WorkerProtocol: if a file breaks the format.
    """
    records = images.load(project_id)
    seen = found = 0
    for image_id in checks:
        record, entry = records.get(image_id), entries.get(image_id)
        path = folder / f"{image_id}.npz"
        if record is None or entry is None or not path.is_file():
            continue
        guesses = guesses_of(path, reading, (record.width, record.height), threshold, split=True)
        seen += 1
        found += int(bool(contradicting_masks(guesses, entry.complete, entry.absent)))
        if live:
            labels.suggest_mask_checks_many(
                project_id,
                [(image_id, guesses, number, run)],
                kind=reading.kind,
                annotation_type=annotation_type,
            )
    return {"images": seen, "found": found}
