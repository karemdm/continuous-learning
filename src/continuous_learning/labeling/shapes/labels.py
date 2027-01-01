"""The polygons and masks of an image: setting them and the dataset view."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import AbsentHasShapes, InvalidRequest, NoReference
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.classes.constants import HUMAN, LABELED, LABELS_FOLDER
from continuous_learning.labeling.classes.filters import clean_source, ensure_shape_type
from continuous_learning.labeling.classes.label_index import (
    LABEL_SUFFIX,
)
from continuous_learning.labeling.classes.records import LabelRecord, promoted_updated, promoted_via, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.shapes.geometry import (
    Mask,
    polygon_to_mask,
)
from continuous_learning.labeling.shapes.mask_files import resolve, write_mask
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.shapes import (
    MASK,
    POLYGON,
    SHAPE_KINDS,
    ShapeInput,
    as_imported,
    class_map,
    merge_shapes,
    polygon_of,
    shape_dataset_item,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import SEGMENTATION, require_type


class ShapeLabels(LabelStore):
    """The polygons and masks of an image: setting them and the dataset view."""

    def set_shapes(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        rev: int,
        *,
        annotation_type: str,
        complete: bool = False,
        absent: Sequence[str] = (),
    ) -> LabelRecord:
        """Save the polygons and masks of an image with its ``complete`` mark and the classes marked absent.

        The request carries the whole state of the image after an edit, in paint order (see
        ``shapes.merge_shapes`` for how each object keeps its provenance); a mask sent without pixels keeps
        its stored file. The new mask files are written before the label file, and the files the label no
        longer points at are removed after it. The classes of the image, its suggestions and its reference
        are not touched.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: every polygon and mask of the image, in display order (a later one is painted on top).
            rev: the revision of the label in the annotation type that the client saw (0 when it had none).
            annotation_type: the annotation type; its label must be a set of polygons and masks.
            complete: True when every object (every region, in a semantic type) of every class is drawn.
            absent: class ids marked "not here"; none of them may have a shape on the image.

        Returns:
            The label as written, with the next revision; when nothing changed it is returned as it is (no
            write, same revision).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a shape or an absent class is not a class of the annotation type.
            InvalidProvenance: if a new shape has a provenance that cannot be a label.
            ShapeInvalid: if a shape is not valid or an id is used twice.
            ShapeDegenerate: if a shape has no area.
            MaskInvalid: if a mask is not of the size of the image.
            AbsentHasShapes: if a class marked absent has a shape on the image.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if a file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            return self._write_shapes(project_id, image_id, shapes, rev, annotation_type, complete, absent)

    def mask_file(self, project_id: str, image_id: str, object_id: str, *, annotation_type: str) -> Path:
        """Give the PNG file of a mask of the label of an image (a reference is never served).

        Args:
            project_id: the project id.
            image_id: the image id.
            object_id: the id of the mask.
            annotation_type: the annotation type.

        Returns:
            The file.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if the label has no mask with that id.
            DamagedFile: if the label file cannot be read or the mask file is missing.
        """
        with self.projects.lock(project_id):
            current = self.get(project_id, image_id, annotation_type=annotation_type)
            found = next(
                (
                    item
                    for item in current.objects
                    if item.get("kind") == MASK and item.get("id") == object_id
                ),
                None,
            )
            if found is None:
                raise InvalidRequest("object_id")
            stored = found.get("png")
            path = (
                resolve(self.projects.path_of(project_id), image_id, stored)
                if isinstance(stored, str)
                else None
            )
            if path is None:
                raise DamagedFile(self.path_of(project_id, image_id))
            if not path.is_file():
                raise DamagedFile(path)
            return path

    def regions(self, project_id: str, image_id: str, *, annotation_type: str) -> dict[str, float]:
        """Read the regions of an image: the union of the polygons and masks of each class, one class a pixel.

        Objects are painted in the order of the label, so where two overlap the later one wins.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            Class id to the share of the image its region covers (0 to 1, rounded to 1e-6), for each class
            that has a pixel, in the order of the classes of the type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            DamagedFile: if the label file or a mask file cannot be read.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        ensure_shape_type(annotation_type)
        numbers = {
            item.id: number for number, item in enumerate(project.classes_of(annotation_type), start=1)
        }
        layers = []
        with self.projects.lock(project_id):
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            current = self._read(project_id, image_id).record(annotation_type)
            for item in current.objects:
                number = numbers.get(str(item.get("class")))
                if number is None or item.get("kind") not in SHAPE_KINDS:
                    continue
                if item.get("kind") == POLYGON:
                    pixels = polygon_to_mask(polygon_of(item), record.width, record.height)
                else:
                    pixels = self._mask_pixels(project_id, image_id, item, record.width, record.height)
                layers.append((number, pixels))
        painted = class_map(layers, record.width, record.height)
        counts = np.bincount(painted.ravel(), minlength=len(numbers) + 1)
        size = max(painted.size, 1)
        return {
            class_id: round(int(counts[number]) / size, 6)
            for class_id, number in numbers.items()
            if counts[number]
        }

    def _write_shapes(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        rev: int,
        annotation_type: str,
        complete: bool,
        absent: Sequence[str],
    ) -> LabelRecord:
        """Save the polygons and masks of an image (see ``set_shapes``); the caller holds the project lock.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: every polygon and mask of the image, in display order.
            rev: the revision the client saw.
            annotation_type: the annotation type.
            complete: the ``complete`` mark.
            absent: the classes marked absent.

        Returns:
            The label as written, or as it was when nothing changed.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        ensure_shape_type(annotation_type)
        for item in shapes:
            find(project, item.class_id, annotation_type)
            clean_source(item.source)
        wanted_absent = tuple(dict.fromkeys(absent))
        for class_id in wanted_absent:
            find(project, class_id, annotation_type)
        record = self.images.load(project_id).get(image_id)
        if record is None:
            raise ImageNotFound(image_id)
        stored, current = self._checked(project_id, image_id, annotation_type, rev)
        stamp = utc_now()
        merged = merge_shapes(current.objects, shapes, image_id, record.width, record.height, stamp)
        drawn = {str(item.get("class")) for item in merged.objects if item.get("kind") in SHAPE_KINDS}
        for class_id in wanted_absent:
            if class_id in drawn:
                raise AbsentHasShapes(class_id)
        if (merged.objects, complete, wanted_absent) == (current.objects, current.complete, current.absent):
            return current  # nothing changed: no write
        folder = self.projects.path_of(project_id)
        for name, data in merged.files.items():
            write_mask(folder, image_id, name, data)
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=merged.objects,
            complete=complete,
            absent=wanted_absent,
            updated=stamp_of(HUMAN, stamp, None),
            reference=self._after_label(current.reference, None, stamp),
        )
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed

    def _mask_pixels(self, project_id: str, image_id: str, item: JsonObject, width: int, height: int) -> Mask:
        """Read the pixels of a stored mask.

        Args:
            project_id: the project id.
            image_id: the image id.
            item: the stored object of kind ``mask``.
            width: the width of the image in pixels.
            height: the height of the image in pixels.

        Returns:
            ``(height, width)`` booleans.

        Raises:
            DamagedFile: if the file is missing, outside the folder of the image or not a mask of its size.
        """
        folder = self.projects.path_of(project_id)
        path = resolve(folder, image_id, str(item.get("png", "")))
        if path is None:
            raise DamagedFile(folder / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}")
        try:
            return decode_png(path.read_bytes(), width, height)
        except (OSError, AppError) as error:
            raise DamagedFile(path) from error

    def shape_dataset(self, project_id: str, *, annotation_type: str = SEGMENTATION) -> list[JsonObject]:
        """Give the dataset view of an annotation type of polygons and masks: what a family learns from.

        Each line is ``shape_dataset_item`` of one image. As for boxes, only the images marked complete are
        read: Complete (every object is drawn) and No object (complete with no object); an In progress image
        may miss objects, which would be taught as background, so it is left out. Reference labels are never
        read.

        Args:
            project_id: the project id.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            One line per image, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            DamagedFile: if ``images.json`` or a label file cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_shape_type(annotation_type)
        folder = self.projects.path_of(project_id)
        lines: list[JsonObject] = []
        with self.projects.lock(project_id):
            known = self.images.load(project_id)
        for image_id, record in self.stamped_records(project_id, annotation_type, known):
            line = shape_dataset_item(folder, image_id, record.objects, record.complete, record.absent)
            if line is not None:
                lines.append(line)
        return lines

    @staticmethod
    def _promoted_shapes(current: LabelRecord) -> LabelRecord:
        """Give the label of an image once its reference polygons and masks move into it.

        A label a person kept to measure comes back as it was (each shape with its ``source``, ``via`` and
        time, and its ``updated``); the shapes of an imported reference come as ``human``, ``via: import``.

        Args:
            current: the label of the annotation type (polygons and masks).

        Returns:
            The new label, with the next revision.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if reference is None or current.state == LABELED:
            raise NoReference(current.image_id)
        stamp = utc_now()
        others = tuple(item for item in current.objects if item.get("kind") not in SHAPE_KINDS)
        given = reference.given
        if given is not None:
            shapes = tuple(dict(item) for item in given.get("objects", []) if item.get("kind") in SHAPE_KINDS)
            absent = tuple(str(item) for item in given.get("absent", []))
        else:
            shapes, absent = as_imported(reference.objects, stamp, promoted_via(reference)), ()
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=(*others, *shapes),
            complete=reference.complete,
            absent=absent,
            updated=promoted_updated(reference, stamp),
            reference=None,
        )
        return changed
