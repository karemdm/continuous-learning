"""The findings the embed job writes: duplicate and similar groups, in ``<project>/curation/findings.json``.

::

    {"format_version": 1, "extractor_fp": "...", "at": "...", "threshold": 0.95, "similar_threshold": 0.9,
     "duplicates": [["<image id>", ...]], "similar": [["<image id>", ...]], "similar_skipped": 0}

The file is written at the end of the embed job, from the vectors it already loaded for the groups, so a
request never computes anything. What depends on the labels (the leaks) is not stored: it is read from the
groups and the current roles each time, so it is never out of date.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import read_json, utc_now, write_json
from continuous_learning.ml.curation.duplicates import (
    SIMILAR_THRESHOLD,
    duplicate_groups,
    similar_groups,
)

FORMAT_VERSION = 1
FINDINGS_FILE = Path("curation") / "findings.json"


@dataclass(frozen=True)
class Findings:
    """The embedding findings of a project.

    Attributes:
        extractor_fp: the extractor whose embeddings were compared.
        at: when they were computed (ISO 8601 UTC).
        threshold: the cosine of the duplicate groups.
        similar_threshold: the lower cosine of the similar band.
        duplicates: the images of each duplicate group.
        similar: the images of each similar group.
        similar_skipped: how many similar groups were too large to list.
    """

    extractor_fp: str
    at: str
    threshold: float
    similar_threshold: float
    duplicates: list[list[str]]
    similar: list[list[str]]
    similar_skipped: int


def write_findings(
    project_dir: Path,
    extractor_fp: str,
    threshold: float,
    ids: Sequence[str],
    vectors: np.ndarray,
    by_image: Mapping[str, str],
) -> Findings:
    """Compute and write the findings of a project.

    Args:
        project_dir: the project folder.
        extractor_fp: the extractor whose embeddings were compared.
        threshold: the cosine of the duplicate groups.
        ids: the image ids, one per row of ``vectors``.
        vectors: float32 (n, dim), L2-normalised rows.
        by_image: the duplicate group of each image.

    Returns:
        The findings written.
    """
    similar, skipped = similar_groups(ids, vectors, by_image)
    found = Findings(
        extractor_fp,
        utc_now(),
        float(threshold),
        SIMILAR_THRESHOLD,
        duplicate_groups(by_image),
        similar,
        skipped,
    )
    write_json(
        project_dir / FINDINGS_FILE,
        {
            "format_version": FORMAT_VERSION,
            "extractor_fp": found.extractor_fp,
            "at": found.at,
            "threshold": found.threshold,
            "similar_threshold": found.similar_threshold,
            "duplicates": found.duplicates,
            "similar": found.similar,
            "similar_skipped": found.similar_skipped,
        },
    )
    return found


def read_findings(project_dir: Path) -> Findings | None:
    """Read the findings of a project.

    Args:
        project_dir: the project folder.

    Returns:
        The findings, or None when the embed job never wrote them.

    Raises:
        DamagedFile: if the file cannot be read or has not the expected shape.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = project_dir / FINDINGS_FILE
    if not path.is_file():
        return None
    data = read_json(path, FORMAT_VERSION)
    try:
        return Findings(
            str(data["extractor_fp"]),
            str(data["at"]),
            float(data["threshold"]),
            float(data["similar_threshold"]),
            [[str(item) for item in group] for group in data["duplicates"]],
            [[str(item) for item in group] for group in data["similar"]],
            int(data["similar_skipped"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DamagedFile(path) from error
