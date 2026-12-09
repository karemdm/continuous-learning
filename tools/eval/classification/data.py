"""The data of the offline evaluations: the cached embeddings of a project and the true class of each image.

The offline harnesses (``tools/eval/classification/*.py``) replay what a person does on real images without
the server.
They read a project of a workspace: its images were imported from one folder per class (the folder name is the
true class) and embedded by the app (a learning embeds every image), so the vectors are the ones the app uses.
Nothing here is shipped in the package; the datasets are never copied into the repository.

The split that plays the reference is random and group-aware: near-duplicate images (cosine at or above the
app's threshold) always fall on the same side, so a picture is never measured against its own copy.
"""

import json
from dataclasses import dataclass
from pathlib import Path, PurePath

import numpy as np

from continuous_learning.ml.core.groups import DEFAULT_THRESHOLD, near_duplicate_groups
from continuous_learning.ml.embeddings.embeddings import EMBEDDINGS_FOLDER, EmbeddingStore

TEST_SHARE = 0.3  # the share of the groups kept as the reference of an evaluation
IMAGE_FOLDERS = ("imgs", "images")  # plain image folders inside a class folder (Magnetic Tile: MT_Crack/Imgs)


@dataclass(frozen=True)
class EvalData:
    """The embedded images of a project with their true classes.

    Attributes:
        name: a short name of the data (the project name).
        ids: the image ids, one per row.
        vectors: float32 ``(n, dim)`` L2-normalised embeddings.
        truth: the true class of each image (the name of the folder it was imported from).
        groups: the near-duplicate group of each image.
    """

    name: str
    ids: list[str]
    vectors: np.ndarray
    truth: list[str]
    groups: list[str]


def true_class(source: str) -> str:
    """Give the true class of an image from the path it was imported from.

    Args:
        source: the full path of the first import (Windows or POSIX).

    Returns:
        The name of the folder that holds the file, or of the one above when that folder is only a plain image
        folder (``IMAGE_FOLDERS``).
    """
    parent = PurePath(source.replace("\\", "/")).parent
    return parent.parent.name if parent.name.lower() in IMAGE_FOLDERS else parent.name


def find_extractor(workspace: Path, extractor: str | None = None) -> str:
    """Pick the embedding folder to read.

    Args:
        workspace: the workspace folder.
        extractor: an extractor fingerprint, or None for the only one the cache holds.

    Returns:
        The fingerprint.

    Raises:
        ValueError: if none is given and the cache holds none or several.
    """
    if extractor is not None:
        return extractor
    folder = workspace / EMBEDDINGS_FOLDER
    found = sorted(item.name for item in folder.iterdir() if item.is_dir()) if folder.is_dir() else []
    if len(found) != 1:
        raise ValueError(f"name the extractor with --extractor; the cache has {found}")
    return found[0]


def load_project(workspace: Path, project_id: str, extractor: str | None = None) -> EvalData:
    """Read the embedded images of a project and their true classes.

    Args:
        workspace: the workspace folder (the one of ``CONTINUOUS_LEARNING_HOME``).
        project_id: the project.
        extractor: the extractor fingerprint, or None for the only one in the cache.

    Returns:
        The data; images without an embedding are left out.
    """
    project_dir = workspace / "projects" / project_id
    name = json.loads((project_dir / "project.json").read_text(encoding="utf-8")).get("name", project_id)
    records = json.loads((project_dir / "images.json").read_text(encoding="utf-8"))["images"]
    store = EmbeddingStore(workspace, find_extractor(workspace, extractor))
    ids, vectors = store.load(sorted(records))
    groups = near_duplicate_groups(ids, vectors, DEFAULT_THRESHOLD)
    truth = [true_class(str(records[image_id]["source"])) for image_id in ids]
    return EvalData(str(name), ids, vectors, truth, [groups[image_id] for image_id in ids])


def split_groups(groups: list[str], seed: int, share: float = TEST_SHARE) -> np.ndarray:
    """Draw the reference of an evaluation: a random share of the near-duplicate groups.

    Args:
        groups: the group of each image.
        seed: the seed of the draw.
        share: the share of the groups that measure.

    Returns:
        A boolean mask, True for the images of the reference.
    """
    names = sorted(set(groups))
    chosen = np.random.default_rng(seed).permutation(len(names))[: round(share * len(names))]
    picked = {names[int(index)] for index in chosen}
    return np.array([group in picked for group in groups])


def pick_support(truth: list[str], pool: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Draw the first examples a person labels: ``per_class`` random images of each class from the pool.

    Args:
        truth: the true class of each image.
        pool: the rows a person may label.
        per_class: examples per class.
        seed: the seed of the draw.

    Returns:
        The rows of the support.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(truth)
    rows: list[int] = []
    for name in sorted(set(truth)):
        members = pool[labels[pool] == name]
        rows.extend(int(row) for row in rng.permutation(members)[:per_class])
    return np.array(sorted(rows), dtype=int)


def write_table(path: Path | None, lines: list[str]) -> None:
    """Print a Markdown table and, when asked, write it to a file.

    Args:
        path: the file, or None to print only.
        lines: the lines of the table.
    """
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if path is not None:
        path.write_text(text, encoding="utf-8")
