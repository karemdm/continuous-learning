"""The suggested masks and regions of an image: the answers of a person and the suggestions of a model."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.review import CHECK, checked_by
from continuous_learning.labeling.classes.constants import LABELED
from continuous_learning.labeling.classes.filters import box_block, ensure_shape_type
from continuous_learning.labeling.classes.records import LabelRecord, changed_guess
from continuous_learning.labeling.classes.review import (
    CORRECT,
    REJECT,
    ReviewOp,
)
from continuous_learning.labeling.shapes.labels import ShapeLabels
from continuous_learning.labeling.shapes.mask_answer import review_many_masks, undo_masks
from continuous_learning.labeling.shapes.mask_files import write_mask
from continuous_learning.labeling.shapes.mask_review import (
    KINDS as MASK_SUGGESTION_KINDS,
)
from continuous_learning.labeling.shapes.mask_review import (
    MaskGuess,
    contradicting_masks,
    mask_suggestions,
    without_rejected_masks,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import SEGMENTATION, require_type


class ShapeAnswers(ShapeLabels):
    """The suggested masks and regions of an image: the answers of a person and the suggestions of a model."""

    def _review_mask(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        batch: bool,
        annotation_type: str,
        run: str | None = None,
    ) -> LabelRecord:
        """Answer suggested masks or regions of an image (``Labels.review`` for the segmentation type).

        The PNG files of new objects are written before the label, and the files nothing points at are
        removed after it (``_store``). The answer is one write whatever the number of objects it adds.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers: the same action on one or more suggestions, written together.
            batch: True for the batch action.
            annotation_type: the annotation type of polygons and masks.
            run: the run of the suggestion the screen showed; another run stored under that id means a newer
                version replaced it (``SuggestionChanged``). None skips the check.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            for op in ops:
                if op.action == CORRECT and op.class_id is not None:
                    find(project, op.class_id, annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = utc_now()
            for op in ops:
                shown = next(
                    (item for item in current.suggestions if item.get("id") == op.suggestion_id), None
                )
                if run is not None and shown is not None and shown.get("run") != run:
                    raise SuggestionChanged(
                        image_id, shown.get("model"), shown.get("run"), changed_guess(current, shown)
                    )
            load = partial(self._mask_pixels, project_id, image_id, width=record.width, height=record.height)
            answer = review_many_masks(box_block(current), ops, batch, stamp, image_id, load)
            folder = self.projects.path_of(project_id)
            for name, data in answer.files.items():
                write_mask(folder, image_id, name, data)
            block = answer.block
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
                updated=answer.updated,
                reference=seen,
                complete=block.complete,
                absent=block.absent,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _undo_mask(self, project_id: str, image_id: str, rev: int, annotation_type: str) -> LabelRecord:
        """Take back the last answer to a suggested mask or region (``Labels.undo_review`` for segmentation).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type of polygons and masks.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            block, updated = undo_masks(box_block(current), current.updated, utc_now())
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

    def suggest_masks_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, Sequence[MaskGuess], int, str]],
        *,
        kind: str,
        annotation_type: str = SEGMENTATION,
    ) -> int:
        """Store the masks or regions a model guessed for many images as suggestions, apart from labels.

        Only an image nobody labelled in the annotation type gets them (no object, no ``complete``, no class
        marked absent); they replace its previous suggestions, ``rejected_suggestions`` stay, and ``rev`` and
        the objects never change. The pixels go to PNG files under ``masks/<image id>/``, written before the
        label, and the files no label points at are removed with the write. A guess that repeats a rejection
        of the image (same class, IoU 0.5) is left out until the rejection is forgotten. Each image is one
        write under the lock of the project; ``answers`` is read one image at a time, so the masks of every
        image are never in memory together.

        Args:
            project_id: the project id.
            answers: ``(image id, guesses, model, run)``; ids the project does not list are skipped.
            kind: ``mask`` (separate objects) or ``region`` (the pixels of a class).
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            How many images got new suggestions.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            InvalidRequest: if ``kind`` is not ``mask`` or ``region``.
            ClassNotFound: if a guess names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_shape_type(annotation_type)
        if kind not in MASK_SUGGESTION_KINDS:
            raise InvalidRequest("kind")
        known = self.images.load(project_id)
        folder = self.projects.path_of(project_id)
        written = 0
        for image_id, guesses, model, run in answers:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                for guess in guesses:
                    find(project, guess.class_id, annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                if current.state == LABELED:
                    continue
                shown = without_rejected_masks(guesses, current.rejected_suggestions, kind, folder, image_id)
                suggestions, files = mask_suggestions(shown, image_id, kind, model, run)
                if suggestions == current.suggestions:
                    continue
                for name, data in files.items():
                    write_mask(folder, image_id, name, data)
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=suggestions)), annotation_type
                )
                written += 1
        return written

    def suggest_mask_checks_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, Sequence[MaskGuess], int, str]],
        *,
        kind: str,
        annotation_type: str = SEGMENTATION,
    ) -> int:
        """Flag the images marked as having no object where a version found masks or regions (checks).

        An image marked complete with no shape, or with a class marked absent and no shape, keeps its label;
        the guesses that contradict a mark (``contradicting_masks``) become suggestions with ``check: true``,
        which replace its previous checks. An image whose answer contradicts nothing loses its previous
        checks. An image that still has other suggestions to review, or where a person already rejected a
        check of the same version, is left alone, as is a guess that repeats a rejection. ``answers`` is read
        one image at a time, as in ``suggest_masks_many``.

        Args:
            project_id: the project id.
            answers: ``(image id, guesses, model, run)``; ids the project does not list are skipped.
            kind: ``mask`` (separate objects) or ``region`` (the pixels of a class).
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            How many images have checks after the write.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            InvalidRequest: if ``kind`` is not ``mask`` or ``region``.
            ClassNotFound: if a guess names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_shape_type(annotation_type)
        if kind not in MASK_SUGGESTION_KINDS:
            raise InvalidRequest("kind")
        known = self.images.load(project_id)
        folder = self.projects.path_of(project_id)
        flagged = 0
        for image_id, guesses, model, run in answers:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                for guess in guesses:
                    find(project, guess.class_id, annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                others = [item for item in current.suggestions if not item.get(CHECK)]
                if current.objects or not (current.complete or current.absent) or others:
                    continue
                if checked_by(current.rejected_suggestions, model):
                    continue
                found = contradicting_masks(guesses, current.complete, current.absent)
                shown = without_rejected_masks(found, current.rejected_suggestions, kind, folder, image_id)
                checks, files = mask_suggestions(shown, image_id, kind, model, run, check=True)
                flagged += int(bool(checks))
                if checks == current.suggestions:
                    continue
                for name, data in files.items():
                    write_mask(folder, image_id, name, data)
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=checks)), annotation_type
                )
        return flagged

    def pending_mask_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None = None
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggested masks and regions of the images pending review (none kept to measure).

        Args:
            project_id: the project id.
            annotation_type: the annotation type of polygons and masks.
            only: when given, only these image ids (a task or a job); ids the project does not have are
                skipped.

        Returns:
            ``[(image_id, suggestions)]`` in import order, the suggestions of kind ``mask`` and ``region`` in
            review order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
        """
        return self._pending_suggestions(project_id, annotation_type, only, MASK_SUGGESTION_KINDS)
