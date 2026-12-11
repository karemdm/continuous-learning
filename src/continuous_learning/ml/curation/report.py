"""The findings of Curation as the interface reads them: duplicates, similar images and leaks, with roles.

The groups come from ``groups.json`` and ``curation/findings.json`` (written by the embed job); the roles and
the excluded images are read now, so a label or an exclusion made a second ago is already in the answer. A
group with fewer than two images that are still in the project and not excluded is no finding any more and is
left out.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.curation.duplicates import duplicate_groups
from continuous_learning.ml.curation.findings import read_findings
from continuous_learning.ml.curation.leaks import find_leaks
from continuous_learning.projects.tasks import Tasks

TAUGHT = "taught"
MEASURE = "measure"
UNLABELED = "unlabeled"


@dataclass(frozen=True)
class _Context:
    """What the images of a group are described with."""

    listed: Mapping[str, ImageRecord]
    hidden: frozenset[str]
    taught: set[str]
    measure: set[str]
    member: Mapping[str, int]


def _describe(context: _Context, group: Sequence[str]) -> list[JsonObject] | None:
    """Describe the images of a group.

    Args:
        context: the roles, the exclusions and the tasks.
        group: the image ids.

    Returns:
        The images still in the project, or None when fewer than two of them are not excluded.
    """
    kept = [item for item in group if item in context.listed]
    if sum(1 for item in kept if item not in context.hidden) < 2:
        return None
    return [
        {
            "id": item,
            "name": context.listed[item].name,
            "task": context.member.get(item),
            "role": TAUGHT if item in context.taught else MEASURE if item in context.measure else UNLABELED,
            "image_state": "excluded" if item in context.hidden else "active",
        }
        for item in kept
    ]


def _listing(context: _Context, found: Sequence[Sequence[str]]) -> list[JsonObject]:
    """Turn groups into their JSON, leaving out the ones that are no finding any more.

    Args:
        context: the roles, the exclusions and the tasks.
        found: the images of each group.

    Returns:
        The groups with their ``id`` and ``images``.
    """
    out: list[JsonObject] = []
    for group in found:
        described = _describe(context, group)
        if described is not None:
            out.append({"id": min(group), "images": described})
    return out


def _leak_list(context: _Context, groups: Sequence[Sequence[str]]) -> list[JsonObject]:
    """Find the leaks among duplicate groups.

    Args:
        context: the roles, the exclusions and the tasks.
        groups: the duplicate groups.

    Returns:
        The leaks with their ``taught`` and ``measure`` ids and their ``images``.
    """
    active = [
        [item for item in group if item in context.listed and item not in context.hidden] for group in groups
    ]
    out: list[JsonObject] = []
    for leak in find_leaks(active, context.taught, context.measure):
        described = _describe(context, leak.members)
        if described is not None:
            out.append(
                {
                    "id": leak.group,
                    "taught": list(leak.taught),
                    "measure": list(leak.measure),
                    "images": described,
                }
            )
    return out


def build_report(
    images: Images, labels: Labels, tasks: Tasks, project_id: str, annotation_type: str
) -> JsonObject:
    """Build the findings of a project for one annotation type.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose roles (taught, kept to measure) are read.

    Returns:
        ``ready`` (the embeddings were grouped), ``extractor_fp``, ``at``, ``threshold``,
        ``similar_threshold``, ``similar_ready`` and ``similar_skipped``, ``counts`` (``duplicates``,
        ``similar``, ``leaks``) and the lists ``duplicates``, ``similar`` and ``leaks``. A group has an
        ``id`` and its ``images`` (``id``, ``name``, ``task``, ``role``, ``image_state``); a leak also names
        its ``taught`` and ``measure`` ids.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    folder = images.projects.path_of(project_id)
    groups = load_groups(folder)
    findings = read_findings(folder)
    measure = labels.reference_ids(project_id, annotation_type)
    context = _Context(
        images.load(project_id),
        images.exclusions.excluded_ids(project_id),
        labels.labeled_ids(project_id, annotation_type) - measure,
        measure,
        tasks.membership(project_id),
    )
    duplicate = [] if groups is None else duplicate_groups(groups.by_image)
    duplicates = _listing(context, duplicate)
    similar = [] if findings is None else _listing(context, findings.similar)
    leaks = _leak_list(context, duplicate)
    return {
        "ready": groups is not None,
        "extractor_fp": None if groups is None else groups.extractor_fp,
        "at": None if groups is None else groups.at,
        "threshold": None if groups is None else groups.threshold,
        "similar_ready": findings is not None,
        "similar_threshold": None if findings is None else findings.similar_threshold,
        "similar_skipped": 0 if findings is None else findings.similar_skipped,
        "counts": {"duplicates": len(duplicates), "similar": len(similar), "leaks": len(leaks)},
        "duplicates": duplicates,
        "similar": similar,
        "leaks": leaks,
    }
