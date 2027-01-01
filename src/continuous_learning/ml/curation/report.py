"""The findings of Curation as the interface reads them: duplicates, similar images and leaks, with roles.

The groups come from ``groups.json`` and ``curation/findings.json`` (written by the embed job). A leak is read
from the groups the measure uses (``data/groups.measure_groups``: the near-duplicate groups joined with the
frames of each video), so the frame of a video kept to measure while the video teaches is a leak here, as it
is left out of the measure; the duplicates stay the near-duplicate groups only. The roles and
the excluded images are read now, so a label or an exclusion made a second ago is already in the answer. A
group with fewer than two images that are still in the project and not excluded is no finding any more and is
left out. The groups are counted in a scope (one task, or the whole project) and listed a page at a time, and
the findings of given images (``finding_flags``, the chips of the images shown) are asked for those images
only, so a large project never sends every group at once.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import load_groups, measure_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import ROLE_MEASURE, ROLE_TAUGHT, ROLE_UNLABELED, Role
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.duplicates import duplicate_groups
from continuous_learning.ml.curation.findings import read_findings
from continuous_learning.ml.curation.leaks import find_leaks
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.tasks import Tasks

CHECKS = ("leaks", "duplicates", "similar")
LEAK = "leak"  # the findings a chip names, in its order
DUPLICATE = "duplicate"
PAGE = 50  # groups of a check in one answer
PAGE_MAX = 200


@dataclass(frozen=True)
class _Context:
    """What the images of a group are described with."""

    listed: Mapping[str, ImageRecord]
    hidden: frozenset[str]
    roles: Mapping[str, Role]
    suggestions: Mapping[str, tuple[str | None, str | None]]
    member: Mapping[str, int]

    def role(self, item: str) -> Role:
        """Give the role of an image (``role_of``, read once for the whole answer).

        Args:
            item: the image id.

        Returns:
            ``taught``, ``measure``, ``in_progress`` or ``unlabeled``.
        """
        return self.roles.get(item, ROLE_UNLABELED)

    def with_role(self, role: Role) -> frozenset[str]:
        """Give the images of a role.

        Args:
            role: the role.

        Returns:
            Their ids.
        """
        return frozenset(item for item, found in self.roles.items() if found == role)


def _suggestion(context: _Context, item: str) -> JsonObject | None:
    """Give the suggestion of an unlabeled image, as the grid of Data shows it.

    Args:
        context: the roles, the suggestions and the tasks.
        item: the image id.

    Returns:
        Its ``class_id`` and ``level``, or None when it has no suggestion to show.
    """
    found = context.suggestions.get(item)
    return None if found is None else {"class_id": found[0], "level": found[1]}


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
            "role": context.role(item),
            "suggestion": _suggestion(context, item),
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
    """Find the leaks among the groups that keep what teaches and what measures apart.

    Args:
        context: the roles, the exclusions and the tasks.
        groups: the groups of two images or more (``data/groups.measure_groups``).

    Returns:
        The leaks with their ``taught`` and ``measure`` ids and their ``images``.
    """
    active = [
        [item for item in group if item in context.listed and item not in context.hidden] for group in groups
    ]
    out: list[JsonObject] = []
    for leak in find_leaks(active, context.with_role(ROLE_TAUGHT), context.with_role(ROLE_MEASURE)):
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


def _lists(
    images: Images, labels: Labels, tasks: Tasks, project_id: str, annotation_type: str
) -> tuple[JsonObject, dict[str, list[JsonObject]], _Context, frozenset[str]]:
    """Read the groups and the findings of a project and describe every group that is still a finding.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose roles (taught, kept to measure) are read.

    Returns:
        What the answer says of the stored groups (``ready``, ``extractor_fp``, ``at``, ``threshold``,
        ``similar_ready``, ``similar_threshold``, ``similar_skipped``), the groups of each check, what the
        groups were described with, and the images the groups cover (the ones embedded when they were made).
    """
    folder = images.projects.path_of(project_id)
    groups = load_groups(folder)
    findings = read_findings(folder)
    context = _Context(
        images.load(project_id),
        images.exclusions.excluded_ids(project_id),
        labels.roles(project_id, annotation_type),
        labels.suggestions(project_id, annotation_type),
        tasks.membership(project_id),
    )
    duplicate = [] if groups is None else duplicate_groups(groups.by_image)
    head: JsonObject = {
        "ready": groups is not None,
        "extractor_fp": None if groups is None else groups.extractor_fp,
        "at": None if groups is None else groups.at,
        "threshold": None if groups is None else groups.threshold,
        "similar_ready": findings is not None,
        "similar_threshold": None if findings is None else findings.similar_threshold,
        "similar_skipped": 0 if findings is None else findings.similar_skipped,
    }
    lists = {
        "leaks": _leak_list(context, duplicate_groups(measure_groups(folder))),
        "duplicates": _listing(context, duplicate),
        "similar": [] if findings is None else _listing(context, findings.similar),
    }
    return head, lists, context, frozenset(() if groups is None else groups.by_image)


def _coverage(context: _Context, grouped: frozenset[str], task: int | None) -> JsonObject:
    """Count the images of a scope the groups cover: fewer than all while the embeddings are being made.

    Args:
        context: the images, the exclusions and the tasks.
        grouped: the images the groups cover.
        task: the task of the scope, or None for the whole project.

    Returns:
        ``covered`` (images of the scope in a group) and ``scope_images`` (images of the scope not excluded).
    """
    scope = [
        item
        for item in context.listed
        if item not in context.hidden and (task is None or context.member.get(item) == task)
    ]
    return {"covered": sum(1 for item in scope if item in grouped), "scope_images": len(scope)}


def in_scope(group: JsonObject, task: int | None) -> bool:
    """Tell whether a group has an image in a scope.

    Args:
        group: the group (``images``, each with its ``task``).
        task: the task of the scope, or None for the whole project.

    Returns:
        True when the scope is the whole project or an image of the group is in the task.
    """
    return task is None or any(image["task"] == task for image in group["images"])


def build_report(
    images: Images,
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    annotation_type: str,
    task: int | None = None,
    page: tuple[str | None, int, int] = (None, 0, PAGE),
) -> JsonObject:
    """Count the findings of one annotation type in a scope, with a page of the groups of a check.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose roles (taught, kept to measure) are read.
        task: the scope: only the groups with an image in this task; None for the whole project.
        page: the check whose groups to give (None gives none), the offset and the number of groups.

    Returns:
        ``ready`` (the embeddings were grouped), ``extractor_fp``, ``at``, ``threshold``,
        ``similar_threshold``, ``similar_ready`` and ``similar_skipped``, ``task``, ``covered`` and
        ``scope_images`` (the images of the scope the groups cover, of all of them), and in the scope
        ``counts`` (groups of ``duplicates``, ``similar`` and ``leaks``) and ``images`` (their images); the
        page ``groups`` of the check and ``groups_total``. A group has an ``id`` and its ``images`` (``id``,
        ``name``, ``task``, ``role`` (``taught``, ``measure``, ``in_progress`` or ``unlabeled``),
        ``suggestion`` (``class_id`` and ``level`` the model suggests for an unlabeled image, else null),
        ``image_state``); a leak also names its ``taught`` and ``measure`` ids.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    head, lists, context, grouped = _lists(images, labels, tasks, project_id, annotation_type)
    scoped = {check: [group for group in lists[check] if in_scope(group, task)] for check in CHECKS}
    check, offset, limit = page
    listed = [] if check is None else scoped[check]
    return {
        **head,
        **_coverage(context, grouped, task),
        "task": task,
        "counts": {check: len(groups) for check, groups in scoped.items()},
        "images": {check: sum(len(group["images"]) for group in groups) for check, groups in scoped.items()},
        "groups": listed[offset : offset + limit],
        "groups_total": len(listed),
    }


def finding_flags(
    images: Images, labels: Labels, tasks: Tasks, project_id: str, annotation_type: str, ids: Iterable[str]
) -> dict[str, list[str]]:
    """Give the findings a chip names for some images (the images a screen shows), in any task.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose roles are read.
        ids: the images.

    Returns:
        Image id to its findings (``leak``, ``duplicate``, in that order); an image with none is left out.
    """
    wanted = set(ids)
    _, lists, _, _ = _lists(images, labels, tasks, project_id, annotation_type)
    flagged: dict[str, list[str]] = {}
    for check, name in (("leaks", LEAK), ("duplicates", DUPLICATE)):
        for group in lists[check]:
            for image in group["images"]:
                if image["id"] in wanted and name not in flagged.setdefault(image["id"], []):
                    flagged[image["id"]].append(name)
    return flagged
