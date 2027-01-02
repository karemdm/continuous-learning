"""The suggested boxes of an image: the answers of a person and the suggestions of a model."""

from collections.abc import Iterable, Sequence
from dataclasses import replace

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import clean_bbox
from continuous_learning.labeling.boxes.review import (
    box_suggestions,
    contradicting,
    model_of,
    review_many,
    undo_boxes,
    used_suggestion_ids,
    with_model_boxes,
    with_text_boxes,
    without_rejected,
)
from continuous_learning.labeling.classes.constants import LABELED
from continuous_learning.labeling.classes.filters import box_block, ensure_box_type
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.classes.review import (
    REJECT,
    ReviewOp,
)
from continuous_learning.labeling.review_store import ReviewStore, waits_for_check
from continuous_learning.labeling.suggestion_tracks import without_tracks
from continuous_learning.projects.project_models import DETECTION, require_type


class BoxAnswers(ReviewStore):
    """The suggested boxes of an image: the answers of a person and the suggestions of a model."""

    def _review_box(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        batch: bool,
        annotation_type: str,
        run: str | None = None,
        use_as_example: bool = False,
    ) -> LabelRecord:
        """Answer suggested boxes of an image (``Labels.review`` for an annotation type of boxes).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers: the same action on one or more suggested boxes, written together.
            batch: True for the batch action.
            annotation_type: the annotation type of boxes.
            run: the run of the suggestion the screen showed; another run stored under that id means a newer
                version replaced it (``SuggestionChanged``). None skips the check.
            use_as_example: with ``batch``, the accepted box also teaches.

        Returns:
            The label as written, with the next revision.

        Raises:
            BoxInvalid: if a moved box is not four finite numbers.
            BoxDegenerate: if a moved box has a side under one pixel of the image.
            BoxOutside: if a moved box is outside the image.
        """
        with self.projects.lock(project_id):
            stored, current = self._open_review(project_id, image_id, rev, ops, annotation_type, run)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            size = (record.width, record.height)
            ops = [
                op if op.bbox is None else replace(op, bbox=clean_bbox(op.bbox, index, *size))
                for index, op in enumerate(ops)
            ]
            stamp = utc_now()
            answered = review_many(box_block(current), ops, batch, stamp, use_as_example)
            return self._write_review(
                project_id, stored, current, answered, ops[0].action == REJECT, stamp, annotation_type
            )

    def _undo_box(self, project_id: str, image_id: str, rev: int, annotation_type: str) -> LabelRecord:
        """Take back the last answer to a suggested box (``Labels.undo_review`` for boxes).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type of boxes.

        Returns:
            The label as written, with the next revision.
        """
        return self._undo_review(project_id, image_id, rev, annotation_type, undo_boxes)

    def suggest_boxes_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Store the boxes a model guessed for many images as suggestions of kind ``box``, apart from labels.

        Only an image nobody labelled in the annotation type gets them (no box, no ``complete``, no class
        marked absent); they replace its previous suggestions apart from those found from a text
        (``with_model_boxes``), ``rejected_suggestions`` stay, and ``rev`` and the boxes never change. A box
        that repeats a rejection of the image (same class, IoU 0.5) is left out until the rejection is
        forgotten. Each image is one write under the lock of the project.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level}], model,
                run}``, ``model`` None when no version answered (``box_suggestions``). Ids the project does
                not list are skipped.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            How many images got new suggestions.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ClassNotFound: if a box names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        known = self.images.load(project_id)
        written = 0
        for image_id, answer in answers:
            if image_id not in known:
                continue
            boxes = list(answer.get("boxes") or [])
            with self.projects.lock(project_id):
                classes = (str(item["class"]) for item in boxes)
                stored, current = self._suggestion_target(project_id, image_id, classes, annotation_type)
                shown = without_rejected(boxes, current.rejected_suggestions)
                before = without_tracks(current.suggestions)
                taken = used_suggestion_ids((), current.rejected_suggestions, current.objects)
                found = box_suggestions(shown, model_of(answer), str(answer["run"]))
                guesses = with_model_boxes(before, found, taken)
                if current.state == LABELED or guesses == before:
                    continue
                self._put_suggestions(project_id, stored, current, guesses, annotation_type)
                written += 1
        return written

    def add_text_boxes_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Add the boxes found from a text to the suggestions of many images (``with_text_boxes``).

        Only an image nobody labelled in the annotation type gets them. The suggestions of a version stay; an
        earlier box from a text of a class that got new boxes is replaced. An image where the text found no
        box, or only boxes that repeat a rejection (same class, IoU 0.5), is left as it was. ``rev`` and the
        boxes never change. Each image is one write under the lock of the project.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level, prompt}],
                model: None, run}``. Ids the project does not list are skipped.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            How many images got at least one box.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ClassNotFound: if a box names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        known = self.images.load(project_id)
        written = 0
        for image_id, answer in answers:
            boxes = list(answer.get("boxes") or [])
            if image_id not in known or not boxes:
                continue
            with self.projects.lock(project_id):
                classes = (str(item["class"]) for item in boxes)
                stored, current = self._suggestion_target(project_id, image_id, classes, annotation_type)
                shown = without_rejected(boxes, current.rejected_suggestions)
                if current.state == LABELED or not shown:
                    continue
                found = box_suggestions(shown, None, str(answer["run"]))
                taken = used_suggestion_ids(
                    current.suggestions, current.rejected_suggestions, current.objects
                )
                merged = with_text_boxes(current.suggestions, found, taken)
                self._put_suggestions(project_id, stored, current, merged, annotation_type)
                written += 1
        return written

    def suggest_checks_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Flag the images marked as having no object where a version found boxes (suggestions to check).

        An image marked complete with no box, or with a class marked absent and no box, keeps its label; the
        boxes of the answer that contradict a mark (``boxes.review.contradicting``) become suggestions with
        ``check: true``, which replace its previous checks. An image whose answer contradicts nothing loses
        its previous checks. An image that still has other suggestions to review, or where a person already
        rejected a check of the same version, is left alone, as is a box that repeats a rejection.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level}], model,
                run}``. Ids the project does not list are skipped.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            How many images have checks after the write.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ClassNotFound: if a box names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        known = self.images.load(project_id)
        flagged = 0
        for image_id, answer in answers:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                classes = (str(item["class"]) for item in answer.get("boxes") or [])
                stored, current = self._suggestion_target(project_id, image_id, classes, annotation_type)
                model = int(answer["model"])
                if not waits_for_check(current, model):
                    continue
                found = contradicting(list(answer.get("boxes") or []), current.complete, current.absent)
                shown = without_rejected(found, current.rejected_suggestions)
                checks = box_suggestions(shown, model, str(answer["run"]), check=True)
                flagged += int(bool(checks))
                if checks == without_tracks(current.suggestions):
                    continue
                self._put_suggestions(project_id, stored, current, checks, annotation_type)
        return flagged
