"""``continuous-learning export``: write the labeled dataset of a project to a new folder."""

import argparse
from pathlib import Path

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.runner import project_options, run_command
from continuous_learning.cli_api.transport import Transport


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``export``.

    Args:
        commands: the sub-parsers of the program.
    """
    export = commands.add_parser(
        "export",
        parents=project_options(),
        help="export a project to a new folder",
        description="Export a project. The folder must be new or empty; nothing is overwritten or deleted.",
    )
    export.add_argument("folder", type=Path, help="the new or empty folder to write to")
    export.add_argument("--scope", choices=("all", "labeled"), default="all", help="images to write")
    export.add_argument(
        "--layout", choices=("folders", "csv"), default="folders", help="class folders or a CSV"
    )
    export.add_argument(
        "--format", default=None, help="boxes or shapes format: coco, yolo, cvat, voc, labelme..."
    )
    export.add_argument("--type", default=None, help="annotation type (default: the first of the project)")
    export.add_argument(
        "--reference",
        action="store_true",
        help="also export the boxes kept to measure (a boxes or shapes format only)",
    )
    export.add_argument("--no-wait", action="store_true", help="queue the job and print it, do not follow it")


def export_project(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the export and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    body: dict[str, object] = {
        "folder": str(args.folder.resolve()),
        "scope": args.scope,
        "layout": args.layout,
        "reference": args.reference,
    }
    for name in ("format", "type"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    job = transport.call("POST", f"/api/projects/{args.project}/export", body)
    return job if args.no_wait else wait_for_job(transport, job)


def run(args: argparse.Namespace) -> int:
    """Run ``export``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, export_project, job_text)
