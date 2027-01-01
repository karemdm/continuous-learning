"""``continuous-learning archive``: write a whole project into one ``.zip``, or read one back as a project."""

import argparse
from pathlib import Path

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.runner import (
    add_no_wait_option,
    common_options,
    id_segment,
    project_options,
    run_command,
    typed_path,
)
from continuous_learning.cli_api.transport import Transport

# What an archive job left out, by reason: the one and other forms (the same words as the archive card).
LEFT_OUT_TEXT: dict[str, tuple[str, str]] = {
    "cache": ("{count} cache file (made again when needed)", "{count} cache files (made again when needed)"),
    "embeddings": (
        "{count} embeddings file (made again when needed)",
        "{count} embeddings files (made again when needed)",
    ),
    "log": ("{count} log file", "{count} log files"),
    "unfinished": ("{count} file of an unfinished training", "{count} files of an unfinished training"),
    "weights": ("{count} weights file (not chosen)", "{count} weights files (not chosen)"),
    "videos": ("{count} original video (not chosen)", "{count} original videos (not chosen)"),
    "unknown": ("{count} file the app does not use", "{count} files the app does not use"),
    "damaged": ("{count} damaged file", "{count} damaged files"),
    "image_missing": ("{count} image the app no longer had", "{count} images the app no longer had"),
    "image_damaged": (
        "{count} image damaged on the disk (left out)",
        "{count} images damaged on the disk (left out)",
    ),
    "images_missing": ("{count} image missing", "{count} images missing"),
    "weights_missing": (
        "{count} version without the files of its model",
        "{count} versions without the files of their models",
    ),
}


def folder_argument(text: str) -> Path:
    """Read the folder of an export, refusing a ``.zip`` name since the archive is named after the project.

    Args:
        text: the argument as typed.

    Returns:
        The folder.

    Raises:
        argparse.ArgumentTypeError: if it is empty or names a ``.zip`` that is not a folder.
    """
    folder = typed_path(text)
    if folder.suffix.lower() == ".zip" and not folder.is_dir():
        raise argparse.ArgumentTypeError(f"'{text}' is a file name; give the folder that will hold the .zip")
    return folder


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``archive`` with its ``export`` and ``import`` actions.

    Args:
        commands: the sub-parsers of the program.
    """
    archive = commands.add_parser(
        "archive",
        parents=[common_options()],
        help="export a whole project to one .zip, or import one as a new project",
    )
    actions = archive.add_subparsers(dest="action", metavar="action", required=True)
    export = actions.add_parser(
        "export",
        parents=project_options(True),
        help="write a project, with its labels and versions, to one .zip",
        description="Write a project into one .zip in a folder that exists (the current one by default),"
        " outside the data folder, under a free name made from the project name. Nothing is overwritten.",
    )
    export.add_argument(
        "folder",
        nargs="?",
        type=folder_argument,
        default=Path(),
        help="the folder that holds the .zip (default: the current folder)",
    )
    export.add_argument("--images", action="store_true", help="also add the original images and masks")
    export.add_argument(
        "--weights",
        action="store_true",
        help="also add the weights of the versions (their licenses are listed in the archive)",
    )
    export.add_argument(
        "--videos",
        action="store_true",
        help="also add the original videos (their frames and where each comes from always go)",
    )
    export.add_argument(
        "--confirm",
        action="store_true",
        help="write to a system folder or the root of a drive anyway",
    )
    imported = actions.add_parser(
        "import",
        parents=[common_options(True)],
        help="read a .zip made by archive export as a new project",
        description="Read an archive as a new project. A project that exists is never changed.",
    )
    imported.add_argument("file", type=typed_path, help="the .zip")
    for sub in (export, imported):
        add_no_wait_option(sub)


def start_archive(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the export or the import of an archive and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    if args.action == "export":
        body: dict[str, object] = {
            "folder": str(args.folder.resolve()),
            "images": args.images,
            "weights": args.weights,
            "videos": args.videos,
            "confirmed": args.confirm,
        }
        job = transport.call("POST", f"/api/projects/{id_segment(args.project)}/archive", body)
    else:
        job = transport.call("POST", "/api/archives/import", {"path": str(args.file.resolve())})
    return job if args.no_wait else wait_for_job(transport, job)


def left_out_text(skipped: object) -> str:
    """Write what an archive job left out, as the archive card says it.

    Args:
        skipped: the ``skipped`` of the job result: reason to count.

    Returns:
        ``Left out: ...`` with each known reason that counts something, in the order of ``LEFT_OUT_TEXT``;
        empty when nothing was left out.
    """
    if not isinstance(skipped, dict):
        return ""
    parts = []
    for reason, (one, other) in LEFT_OUT_TEXT.items():
        count = skipped.get(reason)
        if isinstance(count, int) and count > 0:
            parts.append((one if count == 1 else other).format(count=count))
    return f"Left out: {'; '.join(parts)}" if parts else ""


def archive_text(job: object) -> str:
    """Write the end of an archive job: the line of ``job_text`` and the file or the new project.

    Args:
        job: the job that ended.

    Returns:
        The line of ``job_text``; when the job is done, a line with the ``.zip`` written (export) or the id
        and name of the new project (import), then the line of ``left_out_text`` when something was left out.
    """
    line = job_text(job)
    assert isinstance(job, dict)
    result = job.get("result")
    if job.get("state") != "done" or not isinstance(result, dict):
        return line
    lines = [line]
    if result.get("file"):
        folder = (job.get("params") or {}).get("folder")  # an export names where it wrote the file
        lines.append(f"File: {Path(folder) / result['file'] if folder else result['file']}")
    elif result.get("project"):
        lines.append(f"New project: {result['project']}  {result.get('name', '')}".rstrip())
    left_out = left_out_text(result.get("skipped"))
    if left_out:
        lines.append(left_out)
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Run ``archive export`` or ``archive import``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, start_archive, archive_text)
