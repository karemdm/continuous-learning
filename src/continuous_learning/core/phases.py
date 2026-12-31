"""The steps of a job that the server itself runs, named for the Activity panel.

A worker names its own phases (``predict``, ``train``...) in the lines it writes. The steps the server does
around it get a name here, so a row never sits at its last percentage with nothing said about what runs. The
interface words each name with ``ui.activity.phase.<name>``.
"""

from collections.abc import Callable
from functools import partial
from typing import Protocol

from continuous_learning.core.job import UNIT_ITEMS

__all__ = [
    "DOWNLOAD",
    "IMAGES",
    "LABELS",
    "LOAD",
    "MEASURE",
    "PROJECT_FILES",
    "SUGGEST",
    "VIDEO",
    "WRITE",
    "Reporter",
    "announce",
    "download_progress",
    "report_download",
    "stage_progress",
]

DOWNLOAD = "download"  # the weights of a model, in bytes
LOAD = "load"  # a worker starts and loads its model, before it reports its own steps
MEASURE = "measure"  # the measure of a version on the images kept to measure
WRITE = "write"  # the files of a version (its head, card, answers and order)
SUGGEST = "suggest"  # the suggestions written in the labels
IMAGES = "images"  # an import or an export: the image files are read and added
LABELS = "labels"  # an import or an export: the labels of the images are written
PROJECT_FILES = "project_files"  # an export: the files of the project itself are written
VIDEO = "video"  # a video import reads the video (its frame rate, frames and size) before it takes frames


class Reporter(Protocol):
    """What reports the progress of a job (a ``JobContext``)."""

    def progress(self, done: int, total: int, unit: str = UNIT_ITEMS, phase: str | None = None) -> None:
        """Report the work done.

        Args:
            done: units done.
            total: units in all (0 while unknown).
            unit: what the units count.
            phase: the step of the job.
        """


def announce(context: Reporter, phase: str) -> None:
    """Say that the server entered a step whose size it does not know.

    Args:
        context: where the job reports.
        phase: the name of the step (``load``, ``measure``, ``write``, ``suggest`` or ``video``).
    """
    context.progress(0, 0, UNIT_ITEMS, phase)


def report_download(context: Reporter, done: int, total: int) -> None:
    """Report the bytes of a weights download.

    Args:
        context: where the job reports.
        done: the bytes received.
        total: the bytes expected.
    """
    context.progress(done, total, "bytes", DOWNLOAD)


def download_progress(context: Reporter) -> Callable[[int, int], None]:
    """Give the function a weights download reports to: bytes, in the ``download`` phase.

    Args:
        context: where the job reports.

    Returns:
        A function of the bytes received and the size.
    """
    return partial(report_download, context)


def stage_progress(context: Reporter, phase: str, unit: str = UNIT_ITEMS) -> Callable[[int, int], None]:
    """Give the function a step of a job reports to, so its count is named and restarts under another name.

    Args:
        context: where the job reports.
        phase: the name of the step (``images`` or ``labels``).
        unit: what the units count.

    Returns:
        A function of the units done and the units in all.
    """
    return partial(context.progress, unit=unit, phase=phase)
