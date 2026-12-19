"""The polygons and masks of an image: setting them, converting them and the dataset view."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import AbsentHasShapes, InvalidRequest, NoReference
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.classes.constants import HUMAN, IMPORT, LABELED, LABELS_FOLDER
from continuous_learning.labeling.classes.filters import clean_source, ensure_shape_type
from continuous_learning.labeling.classes.label_index import (
    LABEL_SUFFIX,
)
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.shapes.geometry import (
    Mask,
    mask_to_polygons,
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
    kept_shape,
    merge_shapes,
    polygon_of,
    shape_dataset_item,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import SEGMENTATION, require_type


class ShapeLabels(LabelStore):
    """The polygons and masks of an image: setting them, converting them and the dataset view."""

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

    def convert_shape(
        self,
        project_id: str,
        image_id: str,
        object_id: str,
        rev: int,
        to: str,
        *,
        annotation_type: str,
        tolerance: float | None = None,
    ) -> LabelRecord:
        """Turn a polygon into a mask, or a mask into polygons, keeping its class, place and provenance rule.

        A mask of several parts (pixels joined by a side) gives one polygon per part: the largest keeps the
        id, the others are new objects right after it. The change is an edit of the geometry (``confirmed`` or
        ``accepted_batch`` becomes ``corrected``).

        Args:
            project_id: the project id.
            image_id: the image id.
            object_id: the id of the polygon or mask.
            rev: the revision of the label in the annotation type that the client saw.
            to: ``mask`` or ``polygon``.
            annotation_type: the annotation type; its label must be a set of polygons and masks.
            tolerance: for a mask, how far (in pixels) a vertex may be left out of the outline; None for a
                tolerance by the size of each ring (``mask_to_polygons``).

        Returns:
            The label as written; the same label when the object is already of that kind.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if ``to`` is not a kind of shape, or the image has no such object.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file or the mask file cannot be read.
            WriteFailed: if a file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if to not in SHAPE_KINDS:
            raise InvalidRequest("to")
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            ensure_shape_type(annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            _, current = self._checked(project_id, image_id, annotation_type, rev)
            shapes = [item for item in current.objects if item.get("kind") in SHAPE_KINDS]
            target = next((item for item in shapes if item.get("id") == object_id), None)
            if target is None:
                raise InvalidRequest("object_id")
            if target.get("kind") == to:
                return current
            incoming: list[ShapeInput] = []
            for item in shapes:
                if item is not target:
                    incoming.append(kept_shape(item))
                elif to == MASK:
                    pixels = polygon_to_mask(polygon_of(item), record.width, record.height)
                    incoming.append(ShapeInput(object_id, str(item["class"]), MASK, mask=pixels))
                else:
                    pixels = self._mask_pixels(project_id, image_id, item, record.width, record.height)
                    for number, polygon in enumerate(mask_to_polygons(pixels, tolerance)):
                        incoming.append(
                            ShapeInput(
                                object_id if number == 0 else None,
                                str(item["class"]),
                                POLYGON,
                                points=polygon.points,
                                holes=polygon.holes,
                            )
                        )
            return self._write_shapes(
                project_id, image_id, incoming, rev, annotation_type, current.complete, current.absent
            )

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
            entries = self._index(project_id, annotation_type).entries
            for image_id in known:
                entry = entries.get(image_id)
                if entry is None or not entry.complete:
                    continue
                record = self._read(project_id, image_id).record(annotation_type)
                line = shape_dataset_item(folder, image_id, record.objects, record.complete, record.absent)
                if line is not None:
                    lines.append(line)
        return lines

    def _promote_shapes(
        self, project_id: str, stored: LabelFile, current: LabelRecord, annotation_type: str
    ) -> LabelRecord:
        """Move the reference polygons and masks of an image into its label (the caller holds the lock).

        Args:
            project_id: the project id.
            stored: the label file of the image.
            current: the label of the annotation type.
            annotation_type: the annotation type (polygons and masks).

        Returns:
            The label as written.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if reference is None or current.state == LABELED:
            raise NoReference(stored.image_id)
        stamp = utc_now()
        others = tuple(item for item in current.objects if item.get("kind") not in SHAPE_KINDS)
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=(*others, *as_imported(reference.objects, stamp)),
            complete=reference.complete,
            updated=stamp_of(HUMAN, stamp, IMPORT),
            reference=None,
        )
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed
