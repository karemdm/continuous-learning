"""A person's answers to the suggestions of an image: accept, correct, reject, undo and forget."""

from collections.abc import Sequence
from dataclasses import replace

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo, SuggestionChanged
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.labeling.boxes.box_answers import BoxAnswers
from continuous_learning.labeling.boxes.box_review import (
    KIND as BOX_KIND,
)
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    BATCH,
    BOX_TYPES,
    CONFIRMED,
    CORRECTED,
    HISTORY_MAX,
    HUMAN,
    OBJECT_TYPES,
    SHAPE_TYPES,
    SUGGESTION_KIND,
)
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.labeling.classes.records import ClassLabel, LabelRecord, changed_guess, with_history
from continuous_learning.labeling.classes.review import (
    ACCEPT,
    CORRECT,
    DONT_KNOW,
    FORGET,
    REJECT,
    UNDO,
    ReviewOp,
)
from continuous_learning.labeling.shapes.mask_review import (
    KINDS as MASK_SUGGESTION_KINDS,
)
from continuous_learning.labeling.shapes.shape_answers import ShapeAnswers
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import CLASSIFICATION, Project, require_type


class ClassAnswers(BoxAnswers, ShapeAnswers):
    """A person's answers to the suggestions of an image: accept, correct, reject, undo and forget."""

    def review(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        *,
        batch: bool = False,
        annotation_type: str = CLASSIFICATION,
        run: str | None = None,
        use_as_example: bool = False,
    ) -> LabelRecord:
        """Answer the suggestion of an image: accept it, correct it or reject it (see ``review.py``).

        The class, model, run and level come from the stored suggestion, never from the client, and the label
        keeps them in ``from``. ``updated.via`` says which answer it was, so ``undo_review`` can take it back.
        For an annotation type of boxes the unit is one suggested box (``box_review.py``).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers; exactly one (the class of an image), or for boxes one or more of the same action
                on different suggested boxes (one write, one undo).
            batch: True for the batch action: ``accept`` writes ``accepted_batch`` (the only way to it).
            annotation_type: the annotation type; its label is the class of the whole image or a set of boxes.
            run: the run of the suggestion the screen showed; when given and the stored suggestion comes from
                another run (a newer version replaced it), nothing is written. None skips the check (older
                clients).
            use_as_example: boxes only: with ``batch``, the accepted box also teaches (explicit opt-in).

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class nor a set of boxes.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if there is not exactly one answer, the action is unknown, ``correct`` names no
                class or the suggested one, or ``batch`` is used for anything but ``accept``, or a ``bbox``
                comes with a class of the whole image.
            AbsentHasBoxes: if a box would get a class marked "not here" on the image.
            NoSuggestion: if the image has no live suggestion with that id (a person labelled it, or none), or
                the answer is ``accept``, ``correct`` or ``reject`` on a "Don't know" (the model offers no
                class: a class chosen there is a plain label, and there is no guess to reject).
            ClassNotFound: if ``correct`` names a class the annotation type does not have.
            SuggestionChanged: if ``run`` is given and the stored suggestion comes from another run.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type in BOX_TYPES:
            return self._review_box(
                project_id, image_id, rev, ops, batch, annotation_type, run, use_as_example
            )
        if annotation_type in SHAPE_TYPES:
            if use_as_example:
                raise InvalidRequest("use_as_example")
            return self._review_mask(project_id, image_id, rev, ops, batch, annotation_type, run)
        if len(ops) != 1:
            raise InvalidRequest("ops")
        (op,) = ops
        ensure_image_class_type(annotation_type)
        if use_as_example or op.bbox is not None:
            raise InvalidRequest("use_as_example" if use_as_example else "bbox")
        if op.action not in (ACCEPT, CORRECT, REJECT) or (batch and op.action != ACCEPT):
            raise InvalidRequest("action")
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            guess = current.suggestions[0] if current.class_label is None and current.suggestions else None
            if guess is None or guess.get("id") != op.suggestion_id:
                raise NoSuggestion(image_id)
            if run is not None and guess.get("run") != run:
                raise SuggestionChanged(
                    image_id, guess.get("model"), guess.get("run"), changed_guess(current)
                )
            stamp = now_iso()
            if op.action == REJECT:
                if guess.get("level") == DONT_KNOW:
                    raise NoSuggestion(image_id)  # nothing was offered, so there is nothing to reject
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    suggestions=current.suggestions[1:],
                    rejected_suggestions=(*current.rejected_suggestions, {**guess, "rejected_at": stamp})[
                        -HISTORY_MAX:
                    ],
                    updated={"by": HUMAN, "at": stamp, "via": REJECT},
                )
            else:
                changed = self._answered(project, annotation_type, current, guess, op, batch, stamp)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def undo_review(
        self, project_id: str, image_id: str, rev: int, *, annotation_type: str = CLASSIFICATION
    ) -> LabelRecord:
        """Take back the last review write of an image: it is pending review again.

        An accepted or corrected label is removed (it goes to the history, as any replaced class); a rejected
        suggestion comes back. For boxes, the box an answer added goes and its suggestion comes back. The
        reference of an image that left the measure stays seen (the measure cannot be given back).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type; its label is the class of the whole image or a set of boxes.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class nor a set of boxes.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if ``rev`` is not the current revision.
            NothingToUndo: if the last write of the image is not a review.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type in BOX_TYPES:
            return self._undo_box(project_id, image_id, rev, annotation_type)
        if annotation_type in SHAPE_TYPES:
            return self._undo_mask(project_id, image_id, rev, annotation_type)
        ensure_image_class_type(annotation_type)
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            via = (current.updated or {}).get("via")
            item = current.class_label
            stamp = now_iso()
            updated: JsonObject = {"by": HUMAN, "at": stamp, "via": UNDO}
            if via in (ACCEPT, CORRECT) and item is not None and item.origin is not None:
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    image_classes=(),
                    updated=updated,
                    history=with_history(current, HUMAN, UNDO, stamp),
                )
            elif via == REJECT and current.rejected_suggestions:
                back = dict(current.rejected_suggestions[-1])
                back.pop("rejected_at", None)
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    suggestions=current.suggestions or (back,),
                    rejected_suggestions=current.rejected_suggestions[:-1],
                    updated=updated,
                )
            else:
                raise NothingToUndo(image_id)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def forget_rejection(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        class_id: str,
        *,
        restore: bool = False,
        annotation_type: str = CLASSIFICATION,
    ) -> LabelRecord:
        """Take back the rejections of one class on an image (Info > Forget), or give them back (its Undo).

        The rejections stay in ``rejected_suggestions`` with ``forgotten_at``, so the history still says what
        happened; a forgotten one no longer changes the next suggestion. The suggestion on the image now is
        not rewritten: the next version (or the version made current) offers the class again. In a type of
        boxes the rejected boxes of the class are forgotten: the next suggestions may offer them again; in the
        segmentation type the rejected masks and regions of the class.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            class_id: the class whose rejections are forgotten.
            restore: True to give back the rejections forgotten last (the Undo of the toast).
            annotation_type: the annotation type; its label must be the class of the whole image or a set of
                boxes.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
            ImageNotFound: if the project does not list the image.
            NothingToUndo: if the image has no such rejection to forget (or to give back).
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type not in OBJECT_TYPES:
            ensure_image_class_type(annotation_type)
        kinds = (
            {BOX_KIND}
            if annotation_type in BOX_TYPES
            else set(MASK_SUGGESTION_KINDS)
            if annotation_type in SHAPE_TYPES
            else {SUGGESTION_KIND}
        )
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = now_iso()
            items: list[JsonObject] = []
            touched = False
            for item in current.rejected_suggestions:
                same = item.get("class") == class_id and item.get("kind", SUGGESTION_KIND) in kinds
                if same and restore and item.get("forgotten_at") is not None:
                    item = {key: value for key, value in item.items() if key != "forgotten_at"}
                    touched = True
                elif same and not restore and item.get("forgotten_at") is None:
                    item = {**item, "forgotten_at": stamp}
                    touched = True
                items.append(item)
            if not touched:
                raise NothingToUndo(image_id)
            changed = replace(
                current,
                rev=current.rev + 1,
                rejected_suggestions=tuple(items),
                updated={"by": HUMAN, "at": stamp, "via": FORGET},
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _answered(
        self,
        project: Project,
        annotation_type: str,
        current: LabelRecord,
        guess: JsonObject,
        op: ReviewOp,
        batch: bool,
        stamp: str,
    ) -> LabelRecord:
        """Build the label of an accepted or corrected suggestion (the caller holds the lock and stores it).

        Args:
            project: the project.
            annotation_type: the annotation type.
            current: the label before the answer (no class, a live suggestion).
            guess: the live suggestion.
            op: the answer (``accept`` or ``correct``).
            batch: True for the batch action (``accepted_batch``).
            stamp: the time of the write.

        Returns:
            The label with the class, its provenance and ``from``.

        Raises:
            NoSuggestion: if the suggestion is "Don't know" (no class to accept or correct).
            InvalidRequest: if ``correct`` names no class. Naming the suggested class is an ``accept``: the
                label is ``confirmed``, never ``corrected``.
            ClassNotFound: if ``correct`` names a class the annotation type does not have.
        """
        level = guess.get("level")
        suggested = str(guess.get("class") or "")
        if level == DONT_KNOW or not suggested:
            raise NoSuggestion(current.image_id)
        origin: JsonObject = {
            "model": guess.get("model"),
            "run": guess.get("run"),
            "level": level,
            "class": suggested,
        }
        if op.action == ACCEPT or op.class_id == suggested:  # the same class as the guess is an accept
            class_id = suggested
            source = ACCEPTED_BATCH if batch else CONFIRMED
            via = BATCH if batch else None
        else:
            if op.class_id is None:
                raise InvalidRequest("class_id")
            find(project, op.class_id, annotation_type)
            class_id, source, via = op.class_id, CORRECTED, None
        return replace(
            current,
            rev=current.rev + 1,
            image_classes=(ClassLabel(class_id, source, stamp, via, origin),),
            updated={"by": source, "at": stamp, "via": op.action},
            reference=self._after_label(current.reference, via, stamp),
        )
