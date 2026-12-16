"""The clustering method of a map: the person's choice, kept in ``<project>/curation/clustering.json``.

``auto`` is k-means with k chosen by silhouette (the default), ``kmeans`` is k-means with a chosen k, both in
NumPy (``clusters.py``). ``hdbscan`` and ``ward`` (agglomerative, Ward linkage, a chosen k) need scikit-learn,
which the ``umap`` extra brings to the ML Python; the map job runs them in ``ml/workers/curation_cluster.py``.
Every method is seeded or deterministic, so the same images give the same clusters.
"""

from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import FORMAT_VERSION, read_json, write_json

METHODS = ("auto", "kmeans", "hdbscan", "ward")
NEEDS_SKLEARN = frozenset({"hdbscan", "ward"})
WITH_K = frozenset({"kmeans", "ward"})
K_LOW = 2
K_HIGH = 50
DEFAULT_K = 8
FILE = "clustering.json"
VERSION = 1


@dataclass(frozen=True)
class Choice:
    """A clustering method and its number of clusters.

    Attributes:
        method: one of ``METHODS``.
        k: the number of clusters of ``kmeans`` and ``ward``; None for the others.
    """

    method: str = "auto"
    k: int | None = None

    def label(self) -> str:
        """Give the short name kept with a map: ``auto``, ``kmeans:8``, ``hdbscan`` or ``ward:8``.

        Returns:
            The name.
        """
        return f"{self.method}:{self.k}" if self.k is not None else self.method

    def as_json(self) -> dict[str, str | int | None]:
        """Give the choice as the interface reads it.

        Returns:
            ``method`` and ``k``.
        """
        return {"method": self.method, "k": self.k}


def make_choice(method: str, k: int | None) -> Choice:
    """Make a valid choice: an unknown method is ``auto``; k is kept, within its range, only where it counts.

    Args:
        method: the method asked for.
        k: the number of clusters asked for.

    Returns:
        The choice.
    """
    if method not in METHODS:
        return Choice()
    if method not in WITH_K:
        return Choice(method)
    return Choice(method, max(K_LOW, min(K_HIGH, DEFAULT_K if k is None else int(k))))


def parse_label(text: str) -> Choice:
    """Read the short name kept with a map.

    Args:
        text: ``auto``, ``kmeans:8``, ``hdbscan`` or ``ward:8``.

    Returns:
        The choice (``auto`` when the name is not understood).
    """
    method, _, number = text.partition(":")
    return make_choice(method, int(number) if number.isdigit() else None)


def choice_path(project_dir: Path) -> Path:
    """Give the file of the choice.

    Args:
        project_dir: the project folder.

    Returns:
        The path.
    """
    return project_dir / "curation" / FILE


def read_choice(project_dir: Path) -> Choice:
    """Read the clustering method chosen for a project.

    Args:
        project_dir: the project folder.

    Returns:
        The choice; ``auto`` when none was made or the file cannot be read.
    """
    path = choice_path(project_dir)
    if not path.is_file():
        return Choice()
    try:
        data = read_json(path, VERSION)
    except AppError:
        return Choice()
    k = data.get("k")
    return make_choice(str(data.get("method", "auto")), k if isinstance(k, int) else None)


def write_choice(project_dir: Path, choice: Choice) -> None:
    """Keep the clustering method chosen for a project.

    Args:
        project_dir: the project folder.
        choice: the choice.
    """
    write_json(choice_path(project_dir), {FORMAT_VERSION: VERSION, **choice.as_json()})


def min_cluster_size(count: int) -> int:
    """Give the smallest cluster HDBSCAN keeps for a number of images: 2% of them, at least 5.

    Args:
        count: the number of images.

    Returns:
        The size.
    """
    return max(5, count // 50)
