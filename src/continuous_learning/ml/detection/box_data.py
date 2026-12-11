"""The dataset view a detection family learns from: support boxes with the path, size and group of each image.

``Labels.box_dataset`` gives the support of an annotation type of boxes (docs/models/README.md 2.3.1): the
boxes a person drew, corrected or confirmed (``accepted_batch`` only when the project opts in),
``complete`` and ``absent``; reference boxes and model guesses are never in it. This module turns it into
what a worker reads, since workers never open the project folder:

- ``trainable_boxes`` keeps the classes with at least ``needs.min_per_class`` boxes. The boxes of a class left
  out are removed, and so is the ``complete`` mark of their image (its object would otherwise be background)
  and the class from ``absent``; an image left with nothing is dropped, so it is never a negative.
- ``view_lines`` adds the path of the stored original, its size in pixels and its group (the near-duplicate
  group of ``ml/core/groups.py``, else the image itself) to each line; ``write_view`` writes them as
  ``dataset.jsonl``, one JSON object per line.
- ``main_class`` gives the class an image counts for when the examples are split into training and
  validation by class and group (``ml/core/split.py``): its most frequent class, the smallest id on a tie.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images

VIEW_FILE = "dataset.jsonl"
NO_CLASS = ""  # the class an image with no box counts for in the split (only ``complete`` or ``absent``)


@dataclass(frozen=True)
class BoxSupport:
    """The examples of a detection training once the classes with too few boxes are left out.

    Attributes:
        lines: the dataset view lines kept (``{image_id, objects, absent, complete}``), in order.
        classes: the class ids kept, sorted.
        left_out: for each class left out, its number of boxes.
    """

    lines: list[JsonObject]
    classes: list[str]
    left_out: dict[str, int]

    def counts(self) -> JsonObject:
        """Count what the training learns from, for the model card.

        Returns:
            ``{classes, support_images, instances, per_class}``: the classes kept, the images of the view,
            the boxes and the boxes of each class.
        """
        per_class = Counter(str(item["class"]) for line in self.lines for item in line["objects"])
        return {
            "classes": len(self.classes),
            "support_images": len(self.lines),
            "instances": sum(per_class.values()),
            "per_class": dict(sorted(per_class.items())),
        }


def trainable_boxes(view: Sequence[JsonObject], minimum: int) -> BoxSupport:
    """Keep the classes that have at least ``minimum`` boxes in the dataset view.

    Args:
        view: the lines of ``Labels.box_dataset``.
        minimum: the least boxes a class needs (``needs.min_per_class`` of the family).

    Returns:
        The lines restricted to the kept classes, the kept classes and the count of each class left out.
    """
    counts = Counter(str(item["class"]) for line in view for item in line["objects"])
    kept = {name for name, count in counts.items() if count >= minimum}
    left_out = {name: count for name, count in sorted(counts.items()) if name not in kept}
    lines: list[JsonObject] = []
    for line in view:
        objects = [dict(item) for item in line["objects"] if str(item["class"]) in kept]
        complete = bool(line["complete"]) and len(objects) == len(line["objects"])
        absent = [name for name in line["absent"] if name not in left_out]
        if objects or complete or absent:
            lines.append({**line, "objects": objects, "absent": absent, "complete": complete})
    return BoxSupport(lines, sorted(kept), left_out)


def main_class(line: JsonObject) -> str:
    """Give the class an image counts for in a split by class: its most frequent class.

    Args:
        line: a line of the dataset view.

    Returns:
        The most frequent class of its boxes (the smallest id on a tie), or ``NO_CLASS`` when it has no box.
    """
    counts = Counter(str(item["class"]) for item in line["objects"])
    if not counts:
        return NO_CLASS
    return min(counts, key=lambda name: (-counts[name], name))


def view_lines(
    images: Images, project_id: str, lines: Sequence[JsonObject], groups: Mapping[str, str]
) -> list[JsonObject]:
    """Complete dataset view lines with what a worker needs to read the image.

    Args:
        images: the image store.
        project_id: the project.
        lines: the lines (``{image_id, objects, absent, complete}``).
        groups: image id to near-duplicate group (an image without one is its own group).

    Returns:
        ``{image_id, path, w, h, group, objects, absent, complete}`` for every line whose image the project
        still lists, in order.
    """
    records = images.active(project_id)
    found: list[JsonObject] = []
    for line in lines:
        image_id = str(line["image_id"])
        record = records.get(image_id)
        if record is None:
            continue
        found.append(
            {
                "image_id": image_id,
                "path": str(images.original_path(image_id, record.extension)),
                "w": record.width,
                "h": record.height,
                "group": groups.get(image_id, image_id),
                "objects": list(line["objects"]),
                "absent": list(line["absent"]),
                "complete": bool(line["complete"]),
            }
        )
    return found


def write_view(path: Path, lines: Sequence[JsonObject]) -> None:
    """Write the dataset view as JSON lines (one image per line).

    Args:
        path: the file (``<run>/dataset.jsonl``); its folder is created.
        lines: the lines of ``view_lines``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")
