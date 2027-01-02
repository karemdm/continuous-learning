"""What the answers to suggestions share whatever the shape: the checks, the write and the undo.

``boxes/answers.py`` and ``shapes/answers.py`` answer suggested boxes and suggested masks or regions; what
differs is how an answer changes the block (``review_many`` or ``review_many_masks``) and the mask files
written with it. The checks of a request, the write of the answered block, the undo and the storing of the
suggestions a version gives are the same and live here.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace

from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.review import CHECK, checked_by
from continuous_learning.labeling.classes.filters import box_block
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord, changed_guess
from continuous_learning.labeling.classes.review import CORRECT, ReviewOp
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.review import AnswerBlock
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import require_type

Undo = Callable[[AnswerBlock, JsonObject | None, str], tuple[AnswerBlock, JsonObject]]


class ReviewStore(LabelStore):
    """What the answers to suggestions share whatever the shape: the checks, the write and the undo."""

    def _open_review(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        annotation_type: str,
        run: str | None,
    ) -> tuple[LabelFile, LabelRecord]:
        """Check an answer to suggestions and read the label it changes (under the lock of the project).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers.
            annotation_type: the annotation type.
            run: the run of the suggestion the screen showed; another run stored under that id means a newer
                version replaced it. The ``run`` of an answer, when given, counts for it instead. None (in
                both) skips the check.

        Returns:
            The label file and the current label of the annotation type.

        Raises:
            ClassNotFound: if a correction names a class the annotation type does not have.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if the label changed since ``rev``.
            SuggestionChanged: if a newer version replaced a suggestion answered.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        for op in ops:
            if op.action == CORRECT and op.class_id is not None:
                find(project, op.class_id, annotation_type)
        self._ensure_image(project_id, image_id)
        stored, current = self._checked(project_id, image_id, annotation_type, rev)
        for op in ops:
            shown = next((item for item in current.suggestions if item.get("id") == op.suggestion_id), None)
            seen = op.run if op.run is not None else run
            if seen is not None and shown is not None and shown.get("run") != seen:
                raise SuggestionChanged(
                    image_id, shown.get("model"), shown.get("run"), changed_guess(current, shown)
                )
        return stored, current

    def _write_review(
        self,
        project_id: str,
        stored: LabelFile,
        current: LabelRecord,
        answered: tuple[AnswerBlock, JsonObject],
        rejected: bool,
        stamp: str,
        annotation_type: str,
    ) -> LabelRecord:
        """Write the block an answer gave, with the next revision.

        An answer that is not a rejection marks the reference as seen.

        Args:
            project_id: the project id.
            stored: the label file.
            current: the label before the answer.
            answered: the block after the answer and the ``updated`` of the label.
            rejected: True when the answer rejects.
            stamp: the time of the answer.
            annotation_type: the annotation type.

        Returns:
            The label as written.
        """
        block, updated = answered
        seen = current.reference if rejected else self._after_label(current.reference, None, stamp)
        changed = replace(_with_block(current, block, updated), reference=seen)
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed

    def _undo_review(
        self, project_id: str, image_id: str, rev: int, annotation_type: str, undo: Undo
    ) -> LabelRecord:
        """Take back the last answer to a suggestion of an image.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type.
            undo: takes the answer back from the block (``undo_boxes`` or ``undo_masks``).

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            block, updated = undo(box_block(current), current.updated, utc_now())
            changed = _with_block(current, block, updated)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _suggestion_target(
        self, project_id: str, image_id: str, classes: Iterable[str], annotation_type: str
    ) -> tuple[LabelFile, LabelRecord]:
        """Check the classes a version guessed for an image and read its label (under the project lock).

        Args:
            project_id: the project id.
            image_id: the image id.
            classes: the class ids of the guesses.
            annotation_type: the annotation type.

        Returns:
            The label file and the current label of the annotation type.

        Raises:
            ClassNotFound: if a guess names a class the annotation type does not have.
        """
        project = self.projects.get(project_id)
        for class_id in classes:
            find(project, class_id, annotation_type)
        stored = self._read(project_id, image_id)
        return stored, stored.record(annotation_type)

    def _put_suggestions(
        self,
        project_id: str,
        stored: LabelFile,
        current: LabelRecord,
        suggestions: tuple[JsonObject, ...],
        annotation_type: str,
    ) -> None:
        """Write new suggestions of a label; ``rev`` and the objects stay.

        Args:
            project_id: the project id.
            stored: the label file.
            current: the label of the annotation type.
            suggestions: the suggestions that replace the previous ones.
            annotation_type: the annotation type.
        """
        self._store(
            project_id, stored.with_record(replace(current, suggestions=suggestions)), annotation_type
        )


def waits_for_check(current: LabelRecord, model: int) -> bool:
    """Tell whether a version may flag a label as one to check.

    Args:
        current: the label of the annotation type.
        model: the version that suggests.

    Returns:
        True for a label marked as having no object (complete, or a class absent) with no object, no other
        suggestion to review and no check of the same version rejected.
    """
    others = [item for item in current.suggestions if not item.get(CHECK)]
    if current.objects or not (current.complete or current.absent) or others:
        return False
    return not checked_by(current.rejected_suggestions, model)


def _with_block(current: LabelRecord, block: AnswerBlock, updated: JsonObject) -> LabelRecord:
    """Give a label with the block of an answer and the next revision.

    Args:
        current: the label before the answer.
        block: the block after the answer.
        updated: the ``updated`` of the label after the answer.

    Returns:
        The label.
    """
    return replace(
        current,
        rev=current.rev + 1,
        objects=block.objects,
        suggestions=block.suggestions,
        rejected_suggestions=block.rejected_suggestions,
        updated=updated,
        complete=block.complete,
        absent=block.absent,
    )
