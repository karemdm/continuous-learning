"""The suggested boxes of an image: the answers of a person and the suggestions of a model."""

from collections.abc import Iterable, Sequence
from dataclasses import replace

from continuous_learning.core.errors import (
    SuggestionChanged,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.labeling.boxes.box_review import (
    box_suggestions,
    checked_by,
    contradicting,
    review_many,
    undo_boxes,
    without_rejected,
)
from continuous_learning.labeling.classes.constants import LABELED
from continuous_learning.labeling.classes.filters import box_block, ensure_box_type
from continuous_learning.labeling.classes.records import LabelRecord, changed_guess
from continuous_learning.labeling.classes.review import (
    CORRECT,
    REJECT,
    ReviewOp,
)
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.projects.classes import find
from continuous_learning.projects.projects import (
    DETECTION,
    require_type,
)


class BoxAnswers(LabelStore):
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
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            for op in ops:
                if op.action == CORRECT and op.class_id is not None:
                    find(project, op.class_id, annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = now_iso()
            for op in ops:
                shown = next(
                    (item for item in current.suggestions if item.get("id") == op.suggestion_id), None
                )
                if run is not None and shown is not None and shown.get("run") != run:
                    raise SuggestionChanged(
                        image_id, shown.get("model"), shown.get("run"), changed_guess(current, shown)
                    )
            block, updated = review_many(box_block(current), ops, batch, stamp, use_as_example)
            seen = (
                current.reference
                if ops[0].action == REJECT
                else self._after_label(current.reference, None, stamp)
            )
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=updated,
                reference=seen,
                complete=block.complete,
                absent=block.absent,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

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
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            block, updated = undo_boxes(box_block(current), current.updated, now_iso())
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=updated,
                complete=block.complete,
                absent=block.absent,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def suggest_boxes_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Store the boxes a model guessed for many images as suggestions of kind ``box``, apart from labels.

        Only an image nobody labelled in the annotation type gets them (no box, no ``complete``, no class
        marked absent); they replace its previous suggestions, ``rejected_suggestions`` stay, and ``rev`` and
        the boxes never change. A box that repeats a rejection of the image (same class, IoU 0.5) is left out
        until the rejection is forgotten. Each image is one write under the lock of the project.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level}], model,
                run}``. Ids the project does not list are skipped.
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
                project = self.projects.get(project_id)
                for item in boxes:
                    find(project, str(item["class"]), annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                shown = without_rejected(boxes, current.rejected_suggestions)
                guesses = box_suggestions(shown, int(answer["model"]), str(answer["run"]))
                if current.state == LABELED or guesses == current.suggestions:
                    continue
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=guesses)), annotation_type
                )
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
        boxes of the answer that contradict a mark (``box_review.contradicting``) become suggestions with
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
                project = self.projects.get(project_id)
                for item in answer.get("boxes") or []:
                    find(project, str(item["class"]), annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                model = int(answer["model"])
                others = [item for item in current.suggestions if not item.get("check")]
                if current.objects or not (current.complete or current.absent) or others:
                    continue
                if checked_by(current.rejected_suggestions, model):
                    continue
                found = contradicting(list(answer.get("boxes") or []), current.complete, current.absent)
                shown = without_rejected(found, current.rejected_suggestions)
                checks = box_suggestions(shown, model, str(answer["run"]), check=True)
                flagged += int(bool(checks))
                if checks == current.suggestions:
                    continue
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=checks)), annotation_type
                )
        return flagged
