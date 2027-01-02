"""What a screen shows of an image, and the filters of an image list: ids, the most useful order."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Query

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.boxes.status import box_status
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import has_suggestion, shows_suggestion
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.selection import region_ids
from continuous_learning.ml.embeddings.ranking import LOOKS_NEW, UNSURE, VARIETY
from continuous_learning.ml.embeddings.unknown_report import folder_name
from continuous_learning.ml.versions.versions import read_answers, read_order, suggesting_version
from continuous_learning.projects.image_records import IMAGE_ACTIVE, ImageRecord, VideoFrame, frames_of
from continuous_learning.projects.project_models import ANOMALY, default_type
from continuous_learning.projects.tasks import Tasks
from continuous_learning.web.api.images.images_schemas import (
    IDS_MAX,
    IDS_QUERY_MAX,
    REGION_ID_MAX,
    VIDEO_ID_MAX,
    ImageLabelOut,
    ImageOut,
    ImageReferenceOut,
    ImageSuggestionOut,
    ImageVideoOut,
    ReasonName,
)


def image_out(
    record: ImageRecord,
    entry: LabelEntry | None = None,
    task: int | None = None,
    show_reference: bool = False,
    include_reference: bool = False,
    reasons: Mapping[str, str | None] | None = None,
    image_state: str = IMAGE_ACTIVE,
    annotation_type: str | None = None,
) -> ImageOut:
    """Turn an image of the domain into its JSON shape.

    Args:
        record: the image.
        entry: its entry in the label index, or None.
        task: the id of its task, or None.
        show_reference: True to give the class of its reference label (else only that it has one).
        include_reference: True to say that an image whose reference no person has seen has a suggestion (an
            empty ``suggestion``: no class and no level, so the measure stays blind); by default it has none.
        reasons: the reason of each image in a most useful order; an image kept to measure never gets one.
        image_state: ``active`` or ``excluded``.
        annotation_type: the annotation type of the entry; a type of boxes or shapes gives the ``status``.

    Returns:
        The response model.
    """
    label = None
    if entry is not None and entry.class_id is not None and entry.source is not None:
        label = ImageLabelOut(
            class_id=entry.class_id, source=entry.source, rev=entry.rev, classes=list(entry.class_ids)
        )
    reference = None
    if entry is not None and entry.reference is not None:
        reference = ImageReferenceOut(
            class_id=entry.reference if show_reference else None,
            seen=entry.seen,
            classes=list(entry.reference_classes) if show_reference else [],
        )
    suggestion = None
    if entry is not None and shows_suggestion(entry):
        suggestion = ImageSuggestionOut(
            class_id=entry.suggested, level=entry.level, rejected=list(entry.rejected)
        )
    elif entry is not None and include_reference and has_suggestion(entry):
        suggestion = ImageSuggestionOut(
            class_id=None, level=None
        )  # kept to measure: it has one, the list does not say which
    return ImageOut(
        id=record.id,
        image_state=image_state,
        name=record.name,
        aliases=list(record.aliases),
        width=record.width,
        height=record.height,
        bytes=record.bytes,
        added=record.added,
        group=folder_name(record.group),
        folder=record.folder,
        task=task,
        boxes=0 if entry is None else sum(count for _, count in entry.boxes),
        held=0 if entry is None else sum(count for _, count in entry.held),
        masks=len(record.masks),
        complete=entry is not None and entry.complete,
        absent=0 if entry is None else len(entry.absent),
        status=box_status(entry) if annotation_type in OBJECT_TYPES else None,
        reference=reference,
        label=label,
        suggestion=suggestion,
        reason=reason_out(record.id, entry, reasons),
        video=video_out(record.video),
    )


def video_out(origin: VideoFrame | None) -> ImageVideoOut | None:
    """Give where a frame taken from a video comes from.

    Args:
        origin: the video and the frame of the image, or None.

    Returns:
        The response model, or None for an image that did not come from a video.
    """
    if origin is None:
        return None
    return ImageVideoOut(id=origin.video, frame=origin.frame, time=origin.time)


def reason_out(
    image_id: str, entry: LabelEntry | None, reasons: Mapping[str, str | None] | None
) -> ReasonName | None:
    """Give the reason of an image in a most useful order, never for an image kept to measure.

    Args:
        image_id: the image.
        entry: its entry in the label index, or None.
        reasons: the reason of each image of the order, or None outside such an order.

    Returns:
        ``unsure``, ``looks_new``, ``variety`` or None.
    """
    if reasons is None or (entry is not None and entry.in_evaluation):
        return None
    reason = reasons.get(image_id)
    return cast(ReasonName, reason) if reason in (UNSURE, LOOKS_NEW, VARIETY) else None


def parse_ids(ids: str | None) -> list[str] | None:
    """Read the comma list of the ``ids`` filter.

    Args:
        ids: the query text (None when the filter is not used).

    Returns:
        The ids without blanks or repeats, in the order given (None when the filter is not used).

    Raises:
        InvalidRequest: (422) if the list has more than ``IDS_MAX`` ids.
    """
    if ids is None:
        return None
    wanted = list(dict.fromkeys(part.strip() for part in ids.split(",") if part.strip()))
    if len(wanted) > IDS_MAX:
        raise InvalidRequest("ids")
    return wanted


def useful_of(
    labels: Labels, project_id: str, annotation_type: str
) -> tuple[int | None, list[tuple[str, str | None]] | None]:
    """Find the most useful order of a type: the one kept by the version whose suggestions are shown.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The version number (None without a version) and its order (None when it kept none).
    """
    project_dir = labels.projects.path_of(project_id)
    number = suggesting_version(project_dir, annotation_type)
    return number, None if number is None else read_order(project_dir, number)


def difference_of(answer: object, normal: str | None) -> float:
    """Read how different from Normal an anomaly answer says its image is.

    Args:
        answer: the answer of a version for one image (``class`` and ``score``, the score of its side).
        normal: the id of the Normal class.

    Returns:
        The score of the image on the scale of its version: 0 like Normal, 1 most different; -1 for an answer
        without a score.
    """
    if not isinstance(answer, dict) or not isinstance(answer.get("score"), (int, float)):
        return -1.0
    score = float(answer["score"])
    return 1.0 - score if answer.get("class") == normal else score


def different_of(
    labels: Labels, project_id: str, annotation_type: str
) -> tuple[int | None, list[tuple[str, str | None]] | None]:
    """Find the "most different first" order of an anomaly type, from the answers of the suggesting version.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type (another type than anomaly has no such order).

    Returns:
        The version number (None without a version) and the images it answered for, the most different
        from Normal first, each without a reason (None when the type is not anomaly or the version kept no
        answers).
    """
    if annotation_type != ANOMALY:
        return None, None
    project_dir = labels.projects.path_of(project_id)
    number = suggesting_version(project_dir, annotation_type)
    answers = None if number is None else read_answers(project_dir, number)
    if answers is None:
        return number, None
    classes = labels.projects.get(project_id).classes_of(annotation_type)
    normal = next((item.id for item in classes if item.reserved), None)
    ranked = sorted(answers, key=lambda image_id: -difference_of(answers[image_id], normal))
    return number, [(image_id, None) for image_id in ranked]


def kept_order_of(
    labels: Labels, project_id: str, annotation_type: str, sort: str, suggested: bool | None
) -> tuple[bool, int | None, list[tuple[str, str | None]] | None]:
    """Find the order a version kept that a list asks for with ``sort=useful`` or ``sort=different``.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        sort: the ``sort`` of the list.
        suggested: the ``suggested`` filter of the list (such an order needs one).

    Returns:
        Whether the list asks for such an order, the version number and the order (``useful_of`` and
        ``different_of``); (False, None, None) when it does not ask.
    """
    if sort not in ("useful", "different") or suggested is None:
        return False, None, None
    order_of = different_of if sort == "different" else useful_of
    return True, *order_of(labels, project_id, annotation_type)


@dataclass(frozen=True)
class ListSubset:
    """The images a list is limited to beside its task and job: some ids, a saved region or a video."""

    ids: str | None = None
    region: str | None = None
    video: str | None = None


def subset_query(
    ids: Annotated[str | None, Query(max_length=IDS_QUERY_MAX)] = None,
    region: Annotated[str | None, Query(max_length=REGION_ID_MAX)] = None,
    video: Annotated[str | None, Query(max_length=VIDEO_ID_MAX)] = None,
) -> ListSubset:
    """Read the images a list is limited to beside its task and job.

    Args:
        ids: only these images: a comma list of image ids (up to 500, 422 ``invalid_request`` above; blank
            items are skipped); an id the project does not have matches nothing. It composes (AND) with every
            other filter, including ``task`` and ``job``; in the order of the ids (of the task when given).
        region: only the images of a saved region of Curation, any number (a selection too long for ``ids``);
            it composes like ``ids``, in the order of the region; 422 with ``ids``, 404 ``region_not_found``.
        video: only the frames of this video (the ``id`` of the ``video`` of its images); it composes like
            ``ids``, in the order of the frames when nothing else orders the list.

    Returns:
        The subset.
    """
    return ListSubset(ids, region, video)


SubsetDep = Annotated[ListSubset, Depends(subset_query)]


def listing_scope(
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    annotation_type: str | None,
    task: int | None,
    job: int | None,
    subset: ListSubset,
) -> tuple[str, tuple[str, ...] | None]:
    """Resolve the annotation type and the images a list is limited to (task, job, ids, region, video).

    Args:
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the ``type`` of the request, or None for the default one of the project.
        task: the task, or None.
        job: the job of the task, or None.
        subset: the ids, the saved region of Curation and the video the list is limited to (each may be None).

    Returns:
        The annotation type and the image ids to list in order (None for every image of the project).

    Raises:
        InvalidRequest: if ``job`` comes without ``task``, ``ids`` has too many ids, or both ``ids`` and
            ``region`` are given.
        RegionNotFound: if the region is not in the project.
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    annotation_type = annotation_type or default_type(labels.projects.get(project_id))
    only = None if task is None else tasks.image_ids(project_id, task, job)
    wanted = parse_ids(subset.ids)
    if subset.region is not None:
        if wanted is not None:
            raise InvalidRequest("ids,region")
        wanted = region_ids(labels.projects.path_of(project_id), [subset.region])
    if subset.video is not None:
        frames = frames_of(labels.images.active(project_id), subset.video)
        of_video = set(frames)
        wanted = frames if wanted is None else [image_id for image_id in wanted if image_id in of_video]
    if wanted is not None:
        keep = set(wanted)
        only = tuple(wanted) if only is None else tuple(image_id for image_id in only if image_id in keep)
    return annotation_type, only


def listed_items(
    tasks: Tasks,
    project_id: str,
    page: Iterable[tuple[ImageRecord, LabelEntry | None]],
    show_reference: bool,
    include_reference: bool,
    reasons: Mapping[str, str | None],
    image_state: str = IMAGE_ACTIVE,
    annotation_type: str | None = None,
) -> list[ImageOut]:
    """Turn a page of images and their label entries into the items of a list.

    Args:
        tasks: the task store.
        project_id: the project.
        page: the images of the page with their entries.
        show_reference: whether to give the class of each reference label.
        include_reference: whether the images held back by the reference rule are included.
        reasons: the reason of each image in the most useful order.
        image_state: ``active`` or ``excluded`` (the state of every image of the page).
        annotation_type: the annotation type of the entries (a type of boxes or shapes gives each ``status``).

    Returns:
        The items.
    """
    member = tasks.membership(project_id)
    return [
        image_out(
            record,
            entry,
            member.get(record.id),
            show_reference,
            include_reference,
            reasons,
            image_state,
            annotation_type,
        )
        for record, entry in page
    ]
