"""A person's answers to the suggestions of an image: accept, correct, reject, undo and forget."""

from collections.abc import Sequence
from dataclasses import replace

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo, SuggestionChanged
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.answers import BoxAnswers
from continuous_learning.labeling.boxes.review import (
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
from continuous_learning.labeling.classes.records import (
    ClassLabel,
    LabelRecord,
    changed_guess,
    stamp_of,
    with_removed,
)
from continuous_learning.labeling.classes.review import (
    ACCEPT,
    ACTIONS,
    CORRECT,
    DONT_KNOW,
    FORGET,
    REJECT,
    UNDO,
    ReviewOp,
    apply_rejections,
    rejects_none,
)
from continuous_learning.labeling.shapes.answers import ShapeAnswers
from continuous_learning.labeling.shapes.mask_review import (
    KINDS as MASK_SUGGESTION_KINDS,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import CLASSIFICATION, Project, require_type

SUGGESTED = "suggested"
"""Key of a rejection of one class of a multi-label suggestion: the class the suggestion named then."""

TOGETHER = "together"
"""Key of the rejections of a whole multi-label suggestion, one per class: how many one answer wrote (Undo
takes them back together)."""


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
        For an annotation type of boxes the unit is one suggested box (``boxes/review.py``).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers; exactly one (the class of an image), or for boxes one or more of the same action
                on different suggested boxes (one write, one undo).
            batch: True for the batch action: ``accept`` writes ``accepted_batch`` (the only way to it), or
                ``confirmed`` for an answer a person checked in the sample (``ReviewOp.checked``).
            annotation_type: the annotation type; its label is the class of the whole image, boxes or masks.
            run: the run of the suggestion the screen showed; when given and the stored suggestion comes from
                another run (a newer version replaced it), nothing is written. None skips the check (older
                clients).
            use_as_example: boxes only: with ``batch``, the accepted box also teaches (explicit opt-in).

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class, boxes nor masks.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if there is not exactly one answer, the action is unknown, ``correct`` names no
                class, ``batch`` is used for anything but ``accept``, a ``bbox`` comes with a class of the
                whole image or ``use_as_example`` with anything but boxes. A ``correct`` that names the
                suggested class is an ``accept``.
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
        if use_as_example or op.bbox is not None:
            raise InvalidRequest("use_as_example" if use_as_example else "bbox")
        if op.action not in ACTIONS or (batch and op.action != ACCEPT):
            raise InvalidRequest("action")
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            guess = current.suggestions[0] if current.class_label is None and current.suggestions else None
            if guess is None or guess.get("id") != op.suggestion_id:
                raise NoSuggestion(image_id)
            if run is not None and guess.get("run") != run:
                raise SuggestionChanged(
                    image_id, guess.get("model"), guess.get("run"), changed_guess(current)
                )
            stamp = utc_now()
            if op.action == REJECT:
                changed = _rejected(project, annotation_type, current, guess, op, stamp)
            else:
                as_batch = batch and not op.checked
                changed = self._answered(project, annotation_type, current, guess, op, as_batch, stamp)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def undo_review(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        *,
        annotation_type: str = CLASSIFICATION,
        answer: str | None = None,
    ) -> LabelRecord:
        """Take back the last review write of an image: it is pending review again.

        An accepted or corrected label is removed (it goes to the history, as any replaced class), and so is
        an accepted "none of these"; a rejected suggestion comes back. For boxes, the box an answer added goes
        and its suggestion comes back. The reference of an image that left the measure stays seen (the
        measure cannot be given back).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type; its label is the class of the whole image, boxes or masks.
            answer: for a class of the whole image, the answer to take back (``accept``, ``correct`` or
                ``reject``) when the client knows it: an answer stays undoable after the writes made on the
                image after it were undone (each one is a write of its own). None takes back the last write.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class, boxes nor masks.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if ``rev`` is not the current revision.
            NothingToUndo: if the last write of the image (or ``answer``) is not a review the label can take
                back.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type in BOX_TYPES:
            return self._undo_box(project_id, image_id, rev, annotation_type)
        if annotation_type in SHAPE_TYPES:
            return self._undo_mask(project_id, image_id, rev, annotation_type)
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            via = (current.updated or {}).get("via") if answer is None else answer
            item = current.class_label
            stamp = utc_now()
            updated: JsonObject = stamp_of(HUMAN, stamp, UNDO)
            accepted_none = via == ACCEPT and current.complete and item is None  # "none of these" accepted
            if accepted_none or (via in (ACCEPT, CORRECT) and item is not None and item.origin is not None):
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    image_classes=(),
                    complete=False,
                    updated=updated,
                    history=with_removed(current, (), HUMAN, UNDO, stamp),
                    none_answer=None,
                )
            elif via == REJECT and current.rejected_suggestions and item is None and not current.complete:
                back = dict(current.rejected_suggestions[-1])
                back.pop("rejected_at", None)
                count = int(back.pop(TOGETHER, 1))  # a whole multi-label suggestion: one rejection per class
                one = SUGGESTED in back and count == 1  # one class of a set: the suggestion stayed, masked
                if SUGGESTED in back:
                    back["class"] = back.pop(SUGGESTED)
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    suggestions=(back, *current.suggestions[1:]) if one else current.suggestions or (back,),
                    rejected_suggestions=current.rejected_suggestions[:-count],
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
        class_id: str | None,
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
            class_id: the class whose rejections are forgotten; None for the rejections of a suggested "none
                of these" (several classes per image), so the next suggestion may offer it again.
            restore: True to give back the rejections forgotten last (the Undo of the toast).
            annotation_type: the annotation type; its label must be the class of the whole image, boxes or
                masks.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image, boxes
                nor masks.
            ImageNotFound: if the project does not list the image.
            NothingToUndo: if the image has no such rejection to forget (or to give back).
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        kinds = (
            {BOX_KIND}
            if annotation_type in BOX_TYPES
            else set(MASK_SUGGESTION_KINDS)
            if annotation_type in SHAPE_TYPES
            else {SUGGESTION_KIND}
        )
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            if annotation_type not in OBJECT_TYPES:
                ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = utc_now()
            items: list[JsonObject] = []
            touched = False
            for item in current.rejected_suggestions:
                if class_id is None:
                    same = rejects_none(item)
                else:  # a rejected "none of these" rejects no class
                    same = item.get("class") == class_id and item.get("kind", SUGGESTION_KIND) in kinds
                    same = same and not rejects_none(item)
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
                updated=stamp_of(HUMAN, stamp, FORGET),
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
            The label with the class, its provenance and ``from``; an accepted suggestion of a project with
            several classes per image gives every class of its set (``classes``), each with the same ``from``,
            and an empty set is "none of these" (``complete``, no class, the provenance in ``none_answer``).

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
        chosen = [class_id]
        rows = guess.get("classes")  # the suggested set; empty for "none of these"
        several = annotation_type == CLASSIFICATION and project.multi_label
        if op.action == ACCEPT and several and isinstance(rows, list):
            names = (item.get("class") for item in rows if isinstance(item, dict))
            chosen = list(dict.fromkeys(str(name) for name in names if name))
        return replace(
            current,
            rev=current.rev + 1,
            image_classes=tuple(ClassLabel(name, source, stamp, via, origin) for name in chosen),
            complete=not chosen,
            updated=stamp_of(source, stamp, op.action),
            reference=self._after_label(current.reference, via, stamp),
            none_answer=None if chosen else {"source": source, "from": origin},
        )


def _rejected(
    project: Project,
    annotation_type: str,
    current: LabelRecord,
    guess: JsonObject,
    op: ReviewOp,
    stamp: str,
) -> LabelRecord:
    """Build the label of a rejected suggestion (the caller holds the lock and stores it).

    Without ``class_id`` the whole suggestion goes to ``rejected_suggestions`` and the image is to label
    again; with several classes per image every class of the suggested set is rejected, one rejection each
    (``TOGETHER`` says how many), so the next learning offers none of them and Info forgets them one by one.
    A suggested "none of these" (an empty set) rejects no class (``review.rejects_none``).
    With ``class_id`` (several classes per image) only that class of the suggested set is rejected: the
    suggestion stays, without the class (``review.apply_rejections``). Each rejection keeps the suggestion as
    it was (its class under ``SUGGESTED``), so Undo gives it back whole.

    Args:
        project: the project.
        annotation_type: the annotation type.
        current: the label before the answer (no class, a live suggestion).
        guess: the live suggestion.
        op: the answer (``reject``).
        stamp: the time of the write.

    Returns:
        The label after the rejection.

    Raises:
        NoSuggestion: if the suggestion is "Don't know" (nothing was offered, so there is nothing to reject).
        InvalidRequest: if ``class_id`` is given outside a multi-label classification type, or names a class
            the suggested set does not hold.
    """
    if guess.get("level") == DONT_KNOW:
        raise NoSuggestion(current.image_id)
    entry: JsonObject = {**guess, "rejected_at": stamp}
    entries: tuple[JsonObject, ...] = (entry,)
    suggestions = current.suggestions[1:]
    multi = annotation_type == CLASSIFICATION and project.multi_label
    several = [
        str(item["class"])
        for item in guess.get("classes", [])
        if isinstance(item, dict) and item.get("class")
    ]
    if op.class_id is not None:
        if not multi or op.class_id not in several:
            raise InvalidRequest("class_id")
        entries = ({**entry, "class": op.class_id, SUGGESTED: guess.get("class")},)
        shown = apply_rejections(guess, (*guess.get("rejected", ()), op.class_id))
        suggestions = (shown, *suggestions)
    elif multi and len(several) > 1:
        top = guess.get("class")
        entries = tuple({**entry, "class": name, SUGGESTED: top, TOGETHER: len(several)} for name in several)
    return replace(
        current,
        rev=current.rev + 1,
        suggestions=suggestions,
        rejected_suggestions=(*current.rejected_suggestions, *entries)[-HISTORY_MAX:],
        updated=stamp_of(HUMAN, stamp, REJECT),
    )
