"""Splitting the labelled images of an annotation type into train, validation and test.

A training set exported for another trainer needs three parts that do not share a picture and that keep the
classes in the same proportion. The split is:

- **By share**: each part gets its share of the images (``DEFAULT_SHARES``, 70, 15 and 15); the shares add up
  to 100 and train always has one (``check_shares``).
- **Stratified by class** (on by default): each class is spread over the parts by the same shares. The units
  are placed from the rarest class to the most common, and each goes to the part that still wants the most of
  its rarest class (the iterative stratification of Sechidis et al., 2011), so a small class is placed while
  every part still wants it. An image with several classes (boxes, polygons and masks) counts once for each;
  an image with no object counts in a class of its own (``NO_OBJECT``).
- **Grouped** (on by default): near-copies of one picture and the images of one import batch go to the same
  part, so a copy of a training image never grades the model. Near-copies are the near-duplicate groups of the
  embeddings (``data/groups.py``); an import batch is the folder the images came from
  (``ImageRecord.group``, the group the labelled import draws over, ``reference_split.group_of``).
  A folder is not kept together when it is no batch: when it holds every image of one of its classes (the
  folders of a dataset are often its classes), or when it is larger than the smallest of validation and test
  could take (a dataset imported from one flat folder), see ``batch_groups``. Near-copies and the frames of
  a video (``data/groups.measure_groups``, every video whole, never cut into segments) always stay together.
- **The images kept to measure** are left out, or, when asked, go to test only (with every image grouped with
  them), so the test part holds the check images the app measured on.
- **Every part holds every class** when stratifying: a class with ``FEW_IMAGES`` images or more gets at least
  one image in each part with a share, also when images kept to measure (test only) are included. A unit moves
  from a part that keeps the class (``cover_classes``), but only while no part drifts more than
  ``DRIFT_POINTS`` points from its share; when the images of the class stay together in one unit, are all kept
  to measure or the move would drift too far, the part stays without it and the preview says so
  (``empty_parts``). The preview also gives the shares the split really has (``actual_shares``).
- **Reproducible**: the order of the units comes from a hash of the seed and their smallest image id, so the
  same seed and the same labels always give the same split, whatever the order of the images.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from continuous_learning.core.errors_data import SplitShares
from continuous_learning.labeling.classes.reserve import rank

TRAIN = "train"
VAL = "val"
TEST = "test"
PARTS: tuple[str, ...] = (TRAIN, VAL, TEST)
DEFAULT_SHARES: tuple[int, int, int] = (70, 15, 15)
SHARE_TOTAL = 100
DEFAULT_SEED = 0
NO_OBJECT = ""  # the stratum of an image without a class or an object (never a class id)
FEW_IMAGES = 3  # a class with fewer images than this in a part gets a warning in the preview
DRIFT_POINTS = 5  # how far (in points of the images) covering the classes may move a part from its share
DIFFERS_POINTS = 2  # the preview says so when a part is this many points or more from its share
DRIFT_FLOOR = 2  # but a part may always drift by this many images, so a tiny set can still cover its classes


@dataclass(frozen=True)
class SplitImage:
    """A labelled image of an annotation type, as the split sees it.

    Attributes:
        image_id: the image id.
        classes: the classes it shows, each once (empty for an image with no object).
        batch: the import batch (the folder it was imported from).
        near: its group of near-copies and video frames, or None when it has none.
        measure: True when it is kept to measure (its classes are those of the reference).
    """

    image_id: str
    classes: tuple[str, ...]
    batch: str
    near: str | None = None
    measure: bool = False

    @property
    def strata(self) -> tuple[str, ...]:
        """Give the classes the image counts for in the stratification.

        Returns:
            Its classes, or ``NO_OBJECT`` alone for an image without one.
        """
        return self.classes or (NO_OBJECT,)


@dataclass(frozen=True)
class SplitOptions:
    """How to split.

    Attributes:
        shares: the shares of train, validation and test, in percent (they add up to 100).
        seed: the seed of the order of the units.
        stratify: spread each class over the parts by the shares.
        group: keep near-copies and the images of one import batch in the same part.
        measure: include the images kept to measure (in test only).
    """

    shares: tuple[int, int, int] = DEFAULT_SHARES
    seed: int = DEFAULT_SEED
    stratify: bool = True
    group: bool = True
    measure: bool = False


@dataclass(frozen=True)
class Split:
    """The parts of a split.

    Attributes:
        parts: the image ids of each part (``train``, ``val`` and ``test``), sorted.
        units: how many units (images that stay together) were placed.
    """

    parts: dict[str, tuple[str, ...]]
    units: int


class Links:
    """Union-find over image ids: the images linked together form one unit."""

    def __init__(self, ids: Iterable[str]) -> None:
        """Start with every image in a unit of its own.

        Args:
            ids: the image ids.
        """
        self.parent: dict[str, str] = {image_id: image_id for image_id in ids}

    def find(self, image_id: str) -> str:
        """Find the root of the unit of an image.

        Args:
            image_id: the image id.

        Returns:
            The smallest id of its unit.
        """
        root = image_id
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[image_id] != root:
            self.parent[image_id], image_id = root, self.parent[image_id]
        return root

    def join(self, members: Sequence[str]) -> None:
        """Put some images in one unit.

        Args:
            members: the image ids.
        """
        roots = sorted({self.find(image_id) for image_id in members})
        for root in roots[1:]:
            self.parent[root] = roots[0]


def check_shares(shares: Sequence[int]) -> tuple[int, int, int]:
    """Check the shares of a split.

    Args:
        shares: the shares of train, validation and test, in percent.

    Returns:
        The three shares.

    Raises:
        SplitShares: if there are not three shares from 0 to 100 that add up to 100, with a share for train.
    """
    values = [int(share) for share in shares]
    train, val, test = (values + [0, 0, 0])[:3]
    if len(values) != len(PARTS) or min(values) < 0 or sum(values) != SHARE_TOTAL or train == 0:
        raise SplitShares(train, val, test)
    return train, val, test


def class_counts(items: Iterable[SplitImage]) -> Counter[str]:
    """Count the images of each stratum.

    Args:
        items: the images.

    Returns:
        The images per class (``NO_OBJECT`` for the images without one).
    """
    count: Counter[str] = Counter()
    for item in items:
        count.update(item.strata)
    return count


def batch_groups(items: Sequence[SplitImage], shares: Sequence[int]) -> list[list[str]]:
    """Give the import batches to keep together.

    Args:
        items: the images to split.
        shares: the shares of train, validation and test.

    Returns:
        The image ids of each batch kept together: a batch of at least two images, no larger than the
        smallest of validation and test with a share could take, and that does not hold every image of one of
        its classes (that folder is the class, not a batch). Sorted by their smallest id.
    """
    held = [share for share in shares[1:] if share > 0]
    room = min(held) * len(items) // SHARE_TOTAL if held else 0
    totals = class_counts(items)
    by_batch: dict[str, list[SplitImage]] = defaultdict(list)
    for item in items:
        by_batch[item.batch].append(item)
    kept: list[list[str]] = []
    for members in by_batch.values():
        if len(members) < 2 or len(members) > room:
            continue
        inside = class_counts(members)
        if any(count == totals[name] and count > 1 for name, count in inside.items()):
            continue
        kept.append(sorted(item.image_id for item in members))
    return sorted(kept)


def build_units(items: Sequence[SplitImage], options: SplitOptions) -> list[list[SplitImage]]:
    """Group the images that must stay in one part.

    Args:
        items: the images to split.
        options: the options (``group`` says whether anything is grouped).

    Returns:
        The units, each sorted by image id, sorted by their smallest id.
    """
    links = Links(item.image_id for item in items)
    if options.group:
        near: dict[str, list[str]] = defaultdict(list)
        for item in items:
            if item.near is not None:
                near[item.near].append(item.image_id)
        for members in near.values():
            links.join(members)
        for members in batch_groups(items, options.shares):
            links.join(members)
    units: dict[str, list[SplitImage]] = defaultdict(list)
    for item in sorted(items, key=lambda image: image.image_id):
        units[links.find(item.image_id)].append(item)
    return [units[key] for key in sorted(units)]


@dataclass
class Wants:
    """What each part still wants: images per class and images in all.

    Attributes:
        by_class: the images of each class each part still wants (may go below 0).
        total: the images each part still wants.
    """

    by_class: dict[str, dict[str, float]]
    total: dict[str, float]

    @classmethod
    def start(cls, items: Sequence[SplitImage], shares: Sequence[int]) -> "Wants":
        """Give what each part wants before any image is placed.

        Args:
            items: the images to split.
            shares: the shares of train, validation and test.

        Returns:
            The share of each class and of all the images for each part.
        """
        counts = class_counts(items)
        return cls(
            {
                part: {name: count * share / SHARE_TOTAL for name, count in counts.items()}
                for part, share in zip(PARTS, shares, strict=True)
            },
            {part: len(items) * share / SHARE_TOTAL for part, share in zip(PARTS, shares, strict=True)},
        )

    def take(self, part: str, unit: Sequence[SplitImage]) -> None:
        """Record that a unit went to a part.

        Args:
            part: the part.
            unit: the images of the unit.
        """
        for name, count in class_counts(unit).items():
            self.by_class[part][name] = self.by_class[part].get(name, 0.0) - count
        self.total[part] -= len(unit)


def choose_part(wants: Wants, open_parts: Sequence[str], rarest: str | None) -> str:
    """Choose the part of a unit.

    Args:
        wants: what each part still wants.
        open_parts: the parts with a share, in the order train, validation, test.
        rarest: the rarest class of the unit when stratifying, else None.

    Returns:
        The part that wants the most of the rarest class, then the most images; on a tie, the first part.
    """
    scored = [
        (
            0.0 if rarest is None else wants.by_class[part].get(rarest, 0.0),
            wants.total[part],
            -index,
            part,
        )
        for index, part in enumerate(open_parts)
    ]
    return max(scored)[3]


def split_images(items: Iterable[SplitImage], options: SplitOptions) -> Split:
    """Split images into train, validation and test.

    Args:
        items: the labelled images of the type, with the images kept to measure (``measure``); an image that
            appears twice counts once.
        options: the shares, seed, stratification, grouping and whether the images kept to measure go in.

    Returns:
        The split: an empty one when there is no image. The images kept to measure, when included, are in
        test with every image grouped with them; otherwise they are in no part.

    Raises:
        SplitShares: if the shares are not valid (``check_shares``).
    """
    shares = check_shares(options.shares)
    unique: dict[str, SplitImage] = {}
    for item in items:
        if options.measure or not item.measure:
            unique.setdefault(item.image_id, item)
    chosen = [unique[key] for key in sorted(unique)]
    units = build_units(chosen, SplitOptions(shares, options.seed, options.stratify, options.group))
    counts = class_counts(chosen)
    wants = Wants.start(chosen, shares)
    open_parts = [part for part, share in zip(PARTS, shares, strict=True) if share > 0]
    placed: dict[str, list[list[SplitImage]]] = {part: [] for part in PARTS}
    for unit in order_units(units, counts, options):
        rarest = rarest_class(unit, counts) if options.stratify else None
        part = TEST if any(item.measure for item in unit) else choose_part(wants, open_parts, rarest)
        wants.take(part, unit)
        placed[part].append(unit)
    if options.stratify:
        cover_classes(placed, counts, open_parts, (options.seed, shares))
    ids = {part: sorted(item.image_id for unit in group for item in unit) for part, group in placed.items()}
    return Split({part: tuple(keys) for part, keys in ids.items()}, len(units))


def required_classes(counts: Mapping[str, int]) -> list[str]:
    """Give the classes every part must hold.

    Args:
        counts: the images of each class in the whole split.

    Returns:
        The classes (not ``NO_OBJECT``) with ``FEW_IMAGES`` images or more, the rarest first.
    """
    return sorted(
        (name for name, count in counts.items() if name != NO_OBJECT and count >= FEW_IMAGES),
        key=lambda name: (counts[name], name),
    )


def cover_classes(
    placed: dict[str, list[list[SplitImage]]],
    counts: Mapping[str, int],
    open_parts: Sequence[str],
    plan: tuple[int, Sequence[int]],
) -> None:
    """Move units so that every part with a share holds an image of each class that has enough images.

    The shares decide the placing, but a tiny set can leave a part without a class. A unit then moves from a
    part that keeps an image of every required class of the unit after the move. Units with an image kept to
    measure stay in test. A unit moves only while the source keeps at least its share less ``DRIFT_POINTS`` of
    the images and the target stays within its share plus as much (``drift_room``), so the split stays
    close to the shares asked for. When no unit can move, the part stays without the class (the preview says
    so). The choice depends only on the seed and the image ids, so the same seed gives the same split.

    Args:
        placed: the units of each part (changed in place).
        counts: the images of each class in the whole split.
        open_parts: the parts with a share.
        plan: the seed of the order of the units, and the shares of train, validation and test.
    """
    seed, shares = plan
    required = required_classes(counts)
    held = {part: class_counts(item for unit in units for item in unit) for part, units in placed.items()}
    free = {  # the units a part can give: none with an image kept to measure
        part: [unit for unit in units if not any(item.measure for item in unit)]
        for part, units in placed.items()
    }
    for name in required:
        for part in open_parts:
            if held[part][name] > 0:
                continue
            room = drift_room(placed, shares, part)
            found = donor_unit(free, held, (name, part), set(required), (seed, room))
            if found is not None:
                source, unit = found
                for units in (placed, free):
                    units[source].remove(unit)
                    units[part].append(unit)
                moved = class_counts(unit)
                held[source].subtract(moved)
                held[part].update(moved)


def drift_room(
    placed: Mapping[str, Sequence[Sequence[SplitImage]]], shares: Sequence[int], target: str
) -> dict[str, int]:
    """Give how many images each part may give to a part without drifting too far from the shares.

    Args:
        placed: the units of each part.
        shares: the shares of train, validation and test.
        target: the part that receives.

    Returns:
        By source part, the most images a unit may have to move from it to ``target``: its images above its
        share less the drift, and no more than ``target`` can take up to its share plus the drift. The
        drift is ``DRIFT_POINTS`` of the images, at least ``DRIFT_FLOOR`` images.
    """
    sizes = {part: sum(len(unit) for unit in units) for part, units in placed.items()}
    total = sum(sizes.values())
    drift = max(DRIFT_FLOOR, round(total * DRIFT_POINTS / SHARE_TOTAL))
    wanted = {part: total * share / SHARE_TOTAL for part, share in zip(PARTS, shares, strict=True)}
    take = int(wanted[target] + drift - sizes[target])
    return {part: min(int(sizes[part] - wanted[part] + drift), take) for part in sizes}


def donor_unit(
    free: Mapping[str, Sequence[list[SplitImage]]],
    held: Mapping[str, Counter[str]],
    lacking: tuple[str, str],
    required: set[str],
    limits: tuple[int, Mapping[str, int]],
) -> tuple[str, list[SplitImage]] | None:
    """Find the unit to move to a part that lacks a class.

    Args:
        free: the units of each part free to move (none holds an image kept to measure).
        held: the images of each class in each part.
        lacking: the class the target part lacks, and that part.
        required: the classes every part must hold.
        limits: the seed of the order of the units, and the most images each source part may
            give (``drift_room``).

    Returns:
        The part and the unit: the smallest unit with the class that is free to move, that fits in the room
        and whose part keeps an image of each required class of the unit (a hash of the seed and its smallest
        id on a tie), or None.
    """
    seed, room = limits
    name, target = lacking
    found: list[tuple[tuple[int, str], str, list[SplitImage]]] = []
    for source, units in free.items():
        if source == target:
            continue
        for unit in units:
            if len(unit) > room[source] or not any(name in item.strata for item in unit):
                continue
            inside = class_counts(unit)
            if all(held[source][other] - inside[other] >= 1 for other in inside if other in required):
                found.append(((len(unit), rank(seed, unit[0].image_id)), source, unit))
    if not found:
        return None
    best = min(found, key=lambda candidate: candidate[0])
    return best[1], best[2]


def rarest_class(unit: Sequence[SplitImage], counts: Mapping[str, int]) -> str:
    """Give the rarest class of a unit.

    Args:
        unit: the images of the unit.
        counts: the images of each class in the whole split.

    Returns:
        The class of the unit with the fewest images in all (the smallest id on a tie).
    """
    return min(class_counts(unit), key=lambda name: (counts[name], name))


def order_units(
    units: Sequence[list[SplitImage]], counts: Mapping[str, int], options: SplitOptions
) -> list[list[SplitImage]]:
    """Order the units for placing.

    Args:
        units: the units.
        counts: the images of each class in the whole split.
        options: the options (``seed`` and ``stratify``).

    Returns:
        The units with an image kept to measure first (they go to test whatever the wants); then, when
        stratifying, from the rarest class to the most common; then the larger units first; then by a hash of
        the seed and the smallest image id.
    """
    return sorted(
        units,
        key=lambda unit: (
            not any(item.measure for item in unit),
            counts[rarest_class(unit, counts)] if options.stratify else 0,
            -len(unit),
            rank(options.seed, unit[0].image_id),
        ),
    )


def part_counts(split: Split, items: Iterable[SplitImage]) -> dict[str, Counter[str]]:
    """Count the images of each class in each part.

    Args:
        split: the split.
        items: the images that were split (others are ignored).

    Returns:
        The images per class of each part (``NO_OBJECT`` for the images without one).
    """
    by_id = {item.image_id: item for item in items}
    return {
        part: class_counts(by_id[key] for key in ids if key in by_id) for part, ids in split.parts.items()
    }


def few_images(
    counts: Mapping[str, Counter[str]],
    class_ids: Sequence[str],
    shares: Sequence[int],
    minimum: int = FEW_IMAGES,
) -> list[tuple[str, str, int]]:
    """Find the classes with too few images in a part.

    Args:
        counts: the images per class of each part (``part_counts``).
        class_ids: the classes to check, in order (the classes of the type that have images).
        shares: the shares of train, validation and test; a part without a share is not checked.
        minimum: the fewest images a class should have in a part.

    Returns:
        ``(class id, part, images)`` for each class and part below ``minimum``, by class then part.
    """
    checked = [part for part, share in zip(PARTS, shares, strict=True) if share > 0]
    return [
        (class_id, part, counts[part][class_id])
        for class_id in class_ids
        for part in checked
        if counts[part][class_id] < minimum
    ]


def empty_parts(
    counts: Mapping[str, Counter[str]], class_ids: Sequence[str], shares: Sequence[int]
) -> list[tuple[str, str]]:
    """Find the classes with enough images in all that a part holds none of.

    Args:
        counts: the images per class of each part (``part_counts``).
        class_ids: the classes to check, in order.
        shares: the shares of train, validation and test; a part without a share is not checked.

    Returns:
        ``(class id, part)`` for each class with ``FEW_IMAGES`` images or more in all and none in the part.
    """
    checked = [part for part, share in zip(PARTS, shares, strict=True) if share > 0]
    return [
        (class_id, part)
        for class_id in class_ids
        if sum(counts[part][class_id] for part in PARTS) >= FEW_IMAGES
        for part in checked
        if counts[part][class_id] == 0
    ]


def actual_shares(split: Split) -> dict[str, int]:
    """Give the share of the images each part really has.

    Args:
        split: the split.

    Returns:
        By part, its images in percent of all, rounded (0 for every part when there is no image).
    """
    total = sum(len(ids) for ids in split.parts.values())
    return {part: round(len(ids) * SHARE_TOTAL / total) if total else 0 for part, ids in split.parts.items()}
