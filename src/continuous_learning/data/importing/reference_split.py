"""Choose which labels of an imported dataset teach and which are kept to measure.

A labelled import asks "What are these labels for?". Teaching from a few means ``per_class`` images of
each class become examples and every other labelled image becomes a reference label (see ``labels.py``).
The draw is:

- **Random, stratified by class**: each class gives the same number of examples (or all its images when it has
  fewer).
- **A margin above the floor of the measure** (``examples_of``, every kind of import): a version is measured
  only with ``MEASURE_FLOOR`` reference images (boxes, polygons or masks) in each class, and the reference
  images that are near-duplicates of an example are left out of the measure. So a class that would keep fewer
  than ``KEEP_TO_MEASURE`` images to measure gives fewer examples (never fewer than ``LEAST_EXAMPLES``), as
  long as it can still keep ``MEASURE_FLOOR``; a class too small for that teaches with the number asked. Where
  the floor counts objects, the margin counts the images that show the class: each holds at least one object
  of it, so keeping the images keeps at least as many objects.
- **Every class reaches the number when an image has several classes** (boxes, polygons and masks,
  ``choose_taught_sets``): the classes are served from the rarest to the most common, and each one gets images
  that show it until it has ``per_class`` of them (fewer to keep the margin), counting the ones that already
  teach for another class. Among the images that show it, the ones whose other classes still need examples
  come first, and the ones that would add to a class that already has its number come last (``plan_sets``).
  The choice between kinds of image (sets of classes) depends only on how many images of each kind there are,
  so the preview, which knows those counts, says what the import does; which images of a kind teach is the
  draw below. An image with no object is drawn apart: ``per_class`` of them teach.
- **Whole near-duplicate groups, spread over folders**: inside a class the draw takes one group of each folder
  in turn, so examples do not all come from one folder. A **near-duplicate group by embedding** (when the
  project has one for the image, ``data/groups.py``, written by the embed job; ``group_of``) is taken whole:
  its near-copies all teach or are all kept to measure, as in a grouped split, because the measure leaves out
  an image kept to measure whose group holds an example. Only the last group taken may be split, when no whole
  group fits in what is left of the count (``fill_whole``). An image without a near-duplicate group is drawn
  alone in its import folder. Folders are a poor group when a dataset's folders are its classes; embedding
  groups keep near-copies of one picture together whatever folder they sit in.
- **Reproducible and independent of the order**: an image is ranked by a hash of the seed and its id, so the
  same dataset gives the same examples whatever the order of the files, and importing it again keeps the
  choice. The seed is recorded in the result of the import.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from continuous_learning.data.formats.export_marks import MEASURE as MEASURE_ROLE
from continuous_learning.data.formats.export_marks import TEACH as TEACH_ROLE
from continuous_learning.data.groups import NEAR_PREFIX
from continuous_learning.labeling.classes.reserve import fill_whole, rank

TEACH_SOME = "teach_some"  # N per class teach, the rest is kept to measure (the default)
MEASURE_ALL = "measure_all"  # every label is kept to measure
TEACH_ALL = "teach_all"  # every label teaches
PURPOSES: tuple[str, ...] = (TEACH_SOME, MEASURE_ALL, TEACH_ALL)
DEFAULT_PER_CLASS = 10
MEASURE_FLOOR = 10  # reference images per class below which a version is not measured (ml/measure)
KEEP_TO_MEASURE = 13  # images per class kept to measure when the class can spare them: floor plus margin
LEAST_EXAMPLES = 5  # the fewest examples per class the margin leaves


@dataclass(frozen=True)
class Labelled:
    """An image of the import with the class its dataset gave it.

    Attributes:
        image_id: the image id.
        class_id: the class.
        group: the group of the image (``group_of``).
    """

    image_id: str
    class_id: str
    group: str


def group_of(image_id: str, folder: str, near: Mapping[str, str] | None) -> str:
    """Give the group an image is drawn in.

    Args:
        image_id: the image id.
        folder: the import folder of the image.
        near: the near-duplicate group of each image of the project, or None before the first embed job.

    Returns:
        ``near:<group id>`` when the image has a near-duplicate group, else the folder unchanged (so a project
        without embeddings draws exactly as before).
    """
    if near is not None and image_id in near:
        return NEAR_PREFIX + near[image_id]
    return folder


def _draw(items: list[Labelled], count: int, seed: int) -> list[str]:
    """Draw ``count`` images of one class: one chunk of each group in turn, near-duplicate groups whole.

    Args:
        items: the images of the class.
        count: how many to draw.
        seed: the seed.

    Returns:
        The ids drawn.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for item in items:
        groups[item.group].append(item.image_id)
    queues: list[list[list[str]]] = []
    for name, ids in sorted(groups.items(), key=lambda pair: rank(seed, pair[0])):
        ranked = sorted(ids, key=lambda image_id: rank(seed, image_id))
        queues.append([ranked] if name.startswith(NEAR_PREFIX) else [[image_id] for image_id in ranked])
    depth = max((len(queue) for queue in queues), default=0)
    turns = [queue[step] for step in range(depth) for queue in queues if step < len(queue)]
    return fill_whole(turns, count)


def examples_of(images: int, per_class: int, keep: int) -> int:
    """Give how many images of a class teach, keeping a margin above the floor of the measure.

    Args:
        images: the images of the class that can teach.
        per_class: the examples per class asked.
        keep: the images to keep to measure when the class can spare them (0: no margin).

    Returns:
        ``per_class`` (or every image of a class that has fewer) when that leaves ``keep`` to measure or when
        the class cannot keep ``MEASURE_FLOOR`` anyway; else the images beyond ``keep``, but never fewer than
        ``LEAST_EXAMPLES`` (nor than ``per_class`` when it is lower).
    """
    asked = min(per_class, images)
    least = min(per_class, LEAST_EXAMPLES)
    if keep <= 0 or images - asked >= keep or images - least < MEASURE_FLOOR:
        return asked
    return min(asked, max(least, images - keep))


def choose_taught(
    items: Iterable[Labelled], purpose: str, per_class: int, seed: int, keep: int = 0
) -> set[str]:
    """Decide which images of an import teach.

    Args:
        items: the labelled images (each image once).
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        keep: the images each class keeps to measure when it can spare them (``examples_of``; 0: no margin).

    Returns:
        The ids that teach: all of them for ``teach_all``, none for ``measure_all``, else ``examples_of`` the
        images of each class.
    """
    everyone = list(items)
    if purpose == TEACH_ALL:
        return {item.image_id for item in everyone}
    if purpose == MEASURE_ALL:
        return set()
    by_class: dict[str, list[Labelled]] = defaultdict(list)
    for item in everyone:
        by_class[item.class_id].append(item)
    taught: set[str] = set()
    for members in by_class.values():
        taught.update(_draw(members, examples_of(len(members), per_class, keep), seed))
    return taught


@dataclass(frozen=True)
class Tagged:
    """An image of an import where an image can show several classes (boxes, polygons and masks).

    Attributes:
        image_id: the image id.
        classes: the classes it shows (empty for an image with no object).
        group: the group of the image (``group_of``).
        role: ``teach`` or ``measure`` when the export the image comes from says so, else None.
    """

    image_id: str
    classes: frozenset[str]
    group: str
    role: str | None = None


@dataclass(frozen=True)
class NameSet:
    """A kind of image of a preview: the names it shows and how many images show exactly those.

    Attributes:
        names: the names, in the order they were first found.
        images: the images that show exactly these names.
    """

    names: tuple[str, ...]
    images: int


def name_sets(found: Sequence[Sequence[str]], order: Sequence[str], empty: int = 0) -> list[NameSet]:
    """Count the images of each set of names, for the preview of what teaches (``plan_sets`` on the client).

    Args:
        found: the names of each image with at least one (an image may repeat a name).
        order: every name, in the order it was first found.
        empty: the images with no object that are marked complete (No object): they are drawn apart.

    Returns:
        One item per set of names, in the order the sets were first met, then the empty set when ``empty``.
    """
    place = {name: index for index, name in enumerate(order)}
    count: Counter[tuple[str, ...]] = Counter()
    for names in found:
        count[tuple(sorted(set(names), key=lambda name: place[name]))] += 1
    sets = [NameSet(names, images) for names, images in count.items() if names]
    return [*sets, NameSet((), empty)] if empty else sets


def _cost(
    members: frozenset[str],
    current: str,
    have: Counter[str],
    target: Mapping[str, int],
    place: Mapping[str, int],
) -> tuple[int, int, list[int]]:
    """Rank a set of classes for the next example of a class: lower comes first.

    Args:
        members: the classes of the set.
        current: the class that needs an example.
        have: the examples each class has so far.
        target: the examples each class should get.
        place: the place of each class in the order the classes are served.

    Returns:
        The classes of the set that already have their number, minus the ones that still need examples, then
        the places of its classes (so a tie never depends on the order of the files).
    """
    others = [name for name in members if name != current]
    full = sum(1 for name in others if have[name] >= target[name])
    return full, full - len(others), sorted(place[name] for name in members)


def plan_sets(
    sets: Mapping[frozenset[str], int], per_class: int, names: Mapping[str, str], keep: int = 0
) -> dict[frozenset[str], int]:
    """Count how many images of each set of classes teach, so every class gets its number when it can.

    The number of a class is ``examples_of`` the images that show it: ``per_class``, or fewer to keep ``keep``
    of them to measure. The classes are served from the one with the fewest images (then by name, ignoring
    case). While a class has fewer examples than its number, images that show it are taken from the set that
    ranks first (``_cost``), as many at once as keep that rank: until the set runs out, the class has its
    number or another class of the set reaches it. The empty set (images with no object) gives ``per_class``.

    Args:
        sets: how many images show exactly each set of classes.
        per_class: the examples each class should get.
        names: the name of each class (the tie between classes of as many images); a missing one is its id.
        keep: the images each class keeps to measure when it can spare them (``examples_of``; 0: no margin).

    Returns:
        How many images of each set teach (sets with none are left out).
    """
    taken: Counter[frozenset[str]] = Counter()
    if sets.get(frozenset(), 0) > 0:
        taken[frozenset()] = min(per_class, sets[frozenset()])
    total: Counter[str] = Counter()
    for members, count in sets.items():
        for name in members:
            total[name] += count
    order = sorted(total, key=lambda name: (total[name], names.get(name, name).lower(), name))
    place = {name: index for index, name in enumerate(order)}
    target = {name: examples_of(total[name], per_class, keep) for name in order}
    left = {members: count for members, count in sets.items() if members and count > 0}
    have: Counter[str] = Counter()
    for current in order:
        while have[current] < target[current]:
            options = [members for members, count in left.items() if count > 0 and current in members]
            if not options:
                break
            best = min(options, key=lambda members: _cost(members, current, have, target, place))
            wanting = [target[name] - have[name] for name in best if have[name] < target[name]]
            step = min(left[best], *wanting)
            left[best] -= step
            taken[best] += step
            for name in best:
                have[name] += step
    return {members: count for members, count in taken.items() if count}


def choose_taught_sets(
    items: Iterable[Tagged], purpose: str, per_class: int, seed: int, names: Mapping[str, str], keep: int = 0
) -> set[str]:
    """Decide which images of an import teach when an image can show several classes.

    Args:
        items: the images (each image once) with the classes they show.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        names: the name of each class (``plan_sets``).
        keep: the images each class keeps to measure when it can spare them (``plan_sets``; 0: no margin).

    Returns:
        The ids that teach: all of them for ``teach_all``, none for ``measure_all``, else the count of each
        set of classes ``plan_sets`` gives, drawn among its images as ``choose_taught`` draws a class. An
        image an export of this app kept to measure (``role`` ``measure``) never teaches, and for
        ``teach_some`` an image it says teaches does, so the split of the export is kept; only the images
        with no role are drawn.
    """
    everyone = [item for item in items if item.role != MEASURE_ROLE]
    if purpose == TEACH_ALL:
        return {item.image_id for item in everyone}
    if purpose == MEASURE_ALL:
        return set()
    fixed = {item.image_id for item in everyone if item.role == TEACH_ROLE}
    everyone = [item for item in everyone if item.role != TEACH_ROLE]
    by_set: dict[frozenset[str], list[Labelled]] = defaultdict(list)
    for item in everyone:
        by_set[item.classes].append(Labelled(item.image_id, "", item.group))
    sizes = {members: len(images) for members, images in by_set.items()}
    plan = plan_sets(sizes, per_class, names, keep)
    taught: set[str] = set()
    for members, count in plan.items():
        taught.update(_draw(by_set[members], count, seed))
    return taught | fixed
