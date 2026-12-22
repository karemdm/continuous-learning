"""A data folder with suggestions to review, written without a model (a browser test cannot download one)."""

from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WIDTH, HEIGHT = 160, 120
IMAGE_COUNT = 4
BOXES_PER_IMAGE = (2, 1, 2, 0)  # the last image gets no suggestion
MODEL, RUN = 1, "j1"
BOX_PLACES = ((0.1, 0.1, 0.3, 0.3), (0.55, 0.5, 0.3, 0.35))


def write_images(folder: Path, name: str) -> list[Path]:
    """Write the pictures of a project.

    Args:
        folder: where to write them.
        name: a prefix, so two projects hold files of different names.

    Returns:
        The paths, in the order the project lists them.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(IMAGE_COUNT):
        path = folder / f"{name}-{number}.png"
        Image.new("RGB", (WIDTH, HEIGHT), (40 + 50 * number, 90, 200 - 40 * number)).save(path)
        paths.append(path)
    return paths


def box_answer(class_id: str, count: int) -> dict[str, object]:
    """Give what a detection version stores for an image: ``count`` uncertain boxes, then none.

    Args:
        class_id: the class of the boxes.
        count: how many boxes.

    Returns:
        The answer ``suggest_boxes_many`` takes.
    """
    boxes = [
        {"class": class_id, "bbox": list(BOX_PLACES[at]), "score": 0.4 - 0.1 * at, "level": "uncertain"}
        for at in range(count)
    ]
    return {"boxes": boxes, "model": MODEL, "run": RUN}


def mask_guesses(class_id: str, count: int) -> list[MaskGuess]:
    """Give what a segmentation version stores for an image: ``count`` uncertain masks.

    Args:
        class_id: the class of the masks.
        count: how many masks.

    Returns:
        The guesses, one rectangle of pixels each.
    """
    guesses = []
    for at in range(count):
        x, y, width, height = BOX_PLACES[at]
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[int(y * HEIGHT) : int((y + height) * HEIGHT), int(x * WIDTH) : int((x + width) * WIDTH)] = True
        guesses.append(MaskGuess(class_id, mask, 0.4 - 0.1 * at, "uncertain"))
    return guesses


def seed_projects(home: Path, images_folder: Path) -> dict[str, str]:
    """Create a data folder with two projects of boxes and two of shapes, each with suggestions to review.

    Two of each, so a test may change one without disturbing the others.

    Args:
        home: the data folder to fill (no server may hold it).
        images_folder: where to write the pictures.

    Returns:
        The project ids by name: ``boxes``, ``boxes_more``, ``shapes`` and ``shapes_more``.
    """
    ids: dict[str, str] = {}
    with Workspace.open(home) as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        classes = Classes(projects, labels.count_class)
        for name, annotation_type in (
            ("boxes", "detection"),
            ("boxes_more", "detection"),
            ("shapes", "segmentation"),
            ("shapes_more", "segmentation"),
        ):
            project = projects.create(f"E2E {name}", types=[annotation_type])
            class_id = classes.add(project.id, "thing", annotation_type=annotation_type).id
            paths = write_images(images_folder / name, name)
            images.ingest(
                project.id,
                [Candidate(path, path.name, "e2e") for path in paths],
                lambda *_: None,
                lambda: False,
            )
            by_name = {record.name: image_id for image_id, record in images.load(project.id).items()}
            for path, count in zip(paths, BOXES_PER_IMAGE, strict=True):
                image_id = by_name[path.name]
                if annotation_type == "detection":
                    labels.suggest_boxes_many(project.id, [(image_id, box_answer(class_id, count))])
                else:
                    labels.suggest_masks_many(
                        project.id, [(image_id, mask_guesses(class_id, count), MODEL, RUN)], kind="mask"
                    )
            ids[name] = project.id
    return ids
