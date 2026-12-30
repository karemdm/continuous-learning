"""What an import keeps when it stops and will go on, so its next attempt does not start again.

An import that stops because the app closes or a person pauses it (``JobContext.keeps_files``) writes
``runs/<job id>/import.json``: the files it finished, by path, and its report. The next attempt of the same
job leaves those files out, counts them as done and kept, and adds its own report to theirs; the task the
earlier attempt put its images in stays open for the images that follow. The run folder goes with the job
(``ml/core/resume.py``).

The files a browser uploaded are moved into ``runs/<job id>/uploads`` as soon as the job is queued, with
``files.json``, the name, group and folder of each one (``list_uploads``), so a job that goes on after a
restart or a pause finds them there.
"""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.job_entry import run_dir
from continuous_learning.core.storage import JsonObject, write_json
from continuous_learning.projects.image_records import (
    Added,
    Candidate,
    Duplicate,
    ImportReport,
    Refusal,
    Spooled,
)

EARLIER_FILE = "import.json"
FORMAT_VERSION = 1
UPLOADS_DIR = "uploads"  # in the run folder: the files a browser uploaded, until the import is over
LISTING_FILE = "files.json"  # in the folder of the uploads: what each file is


@dataclass(frozen=True)
class Earlier:
    """What the earlier attempts of a folder import finished.

    Attributes:
        paths: the files they finished (images and the masks kept with them), by path.
        images: the images among them (the progress counts images).
        report: their report; ``masks_unsure`` is of the whole folder, as the first attempt found it.
    """

    paths: frozenset[str] = frozenset()
    images: int = 0
    report: ImportReport = field(default_factory=ImportReport)


def earlier_file(workspace_root: Path, job_id: str) -> Path:
    """Name the file a folder import keeps for its next attempt.

    Args:
        workspace_root: the workspace.
        job_id: the job.

    Returns:
        ``runs/<job id>/import.json``.
    """
    return run_dir(workspace_root, job_id) / EARLIER_FILE


def read_earlier(path: Path) -> Earlier | None:
    """Read what the earlier attempts of the job finished.

    Args:
        path: the file (``earlier_file``).

    Returns:
        What they finished, or None when there is no file or it cannot be read (the import starts again; the
        images it finds in the project count as duplicates).
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        report = ImportReport(
            added=[Added(str(item[0]), str(item[1])) for item in data["added"]],
            duplicates=[
                Duplicate(str(item[0]), str(item[1]), bool(item[2]), str(item[3]))
                for item in data["duplicates"]
            ],
            restored=[Added(str(item[0]), str(item[1])) for item in data.get("restored", [])],
            refused=[Refusal(str(item[0]), str(item[1]), dict(item[2])) for item in data["refused"]],
            masks=int(data["masks"]),
            masks_unsure=int(data["masks_unsure"]),
            task=data["task"] if isinstance(data["task"], dict) else None,
        )
        return Earlier(frozenset(str(item) for item in data["paths"]), int(data["images"]), report)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None


def merged(earlier: Earlier, report: ImportReport) -> ImportReport:
    """Add the report of this attempt to the one of the earlier attempts.

    Args:
        earlier: what the earlier attempts finished.
        report: what this attempt did (its ``taken`` stays its own).

    Returns:
        The report of the whole import.
    """
    added = earlier.report.added + report.added
    task = report.task or earlier.report.task
    return ImportReport(
        added=added,
        duplicates=earlier.report.duplicates + report.duplicates,
        restored=earlier.report.restored + report.restored,
        refused=earlier.report.refused + report.refused,
        ignored=report.ignored,
        ignored_names=report.ignored_names,
        unreadable=report.unreadable,
        data_folders=report.data_folders,
        cancelled=report.cancelled,
        masks=earlier.report.masks + report.masks,
        masks_unsure=earlier.report.masks_unsure if earlier.paths else report.masks_unsure,
        resolved=report.resolved,
        task=None if task is None else {**task, "images": len(added)},
        taken=report.taken,
    )


def keep_earlier(path: Path, earlier: Earlier, candidates: Sequence[Candidate], report: ImportReport) -> None:
    """Write what the attempts so far finished, for the next attempt.

    Args:
        path: the file (``earlier_file``).
        earlier: what the attempts before this one finished.
        candidates: the files this attempt was given (``report.taken`` holds positions in it).
        report: the whole report so far (``merged``), with ``taken`` of this attempt.
    """
    paths = sorted(
        earlier.paths | {str(candidates[position].path) for entry in report.taken for position in entry}
    )
    data: JsonObject = {
        "format_version": FORMAT_VERSION,
        "paths": paths,
        "images": earlier.images + len(report.taken),
        "added": [[item.id, item.name] for item in report.added],
        "duplicates": [[item.id, item.name, item.alias, item.path] for item in report.duplicates],
        "restored": [[item.id, item.name] for item in report.restored],
        "refused": [[item.name, item.code, item.params] for item in report.refused],
        "masks": report.masks,
        "masks_unsure": report.masks_unsure,
        "task": report.task,
    }
    write_json(path, data)


def uploads_folder(workspace_root: Path, job_id: str) -> Path:
    """Name the folder that holds the files a browser uploaded for an import job.

    Args:
        workspace_root: the workspace.
        job_id: the job.

    Returns:
        ``runs/<job id>/uploads``.
    """
    return run_dir(workspace_root, job_id) / UPLOADS_DIR


def list_uploads(spooled: Spooled) -> None:
    """Write beside the uploaded files what each one is (``files.json``), so they can be read again anywhere.

    Args:
        spooled: the files copied by ``Images.spool_uploads``, all in ``spooled.folder``.
    """
    rows = [[item.path.name, item.name, item.group, item.source, item.folder] for item in spooled.candidates]
    write_json(spooled.folder / LISTING_FILE, {"format_version": FORMAT_VERSION, "files": rows})


def settle_uploads(spooled: Path, folder: Path) -> None:
    """Move the uploaded files into the run folder of their job, once (the first caller moves them).

    Args:
        spooled: the temporary folder they were copied to.
        folder: ``uploads_folder`` of the job.
    """
    if folder.is_dir():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(spooled, folder)
    except OSError:
        if not folder.is_dir():  # not moved by another caller at the same moment
            raise


def read_uploads(folder: Path) -> list[Candidate]:
    """Read the uploaded files of a job, in the order they were sent.

    Args:
        folder: ``uploads_folder`` of the job.

    Returns:
        The files to import; none when the folder or its listing is gone.
    """
    try:
        rows = json.loads((folder / LISTING_FILE).read_text(encoding="utf-8"))["files"]
        return [
            Candidate(folder / str(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4]))
            for row in rows
        ]
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return []
