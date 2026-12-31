"""``continuous-learning versions`` and ``suggest``: list versions, make one current, suggest."""

import argparse
import sys
from typing import Any

from continuous_learning.cli_api.jobs import METRIC_NAMES, job_text, measured_images, wait_for_job
from continuous_learning.cli_api.runner import (
    add_device_option,
    add_no_wait_option,
    add_type_option,
    columns_text,
    id_segment,
    local_time,
    positive_number,
    project_options,
    resolve_type,
    run_command,
)
from continuous_learning.cli_api.transport import Transport

HEADER = ("Version", "Family", "Created", "Measure")


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``versions`` and ``suggest``.

    Args:
        commands: the sub-parsers of the program.
    """
    versions = commands.add_parser(
        "versions",
        parents=project_options(),
        help="list the versions of a type, newest first",
        description=(
            "List the versions a type learned, newest first, with the current one marked. With --current N "
            "version N becomes the current one instead: from then on only it writes the suggestions."
        ),
    )
    add_type_option(versions)
    versions.add_argument(
        "--current", type=positive_number, default=None, metavar="N", help="make version N current"
    )
    suggest = commands.add_parser(
        "suggest",
        parents=project_options(),
        help="suggest labels for the images added since the version that suggests was made",
        description=(
            "Run the current version on the images nobody labeled, so the images added after a learn get "
            "suggestions without a new version. While no version is current, the newest one answers."
        ),
    )
    add_type_option(suggest)
    add_device_option(suggest)
    add_no_wait_option(versions, "with --current")
    add_no_wait_option(suggest)


def make_current(transport: Transport, args: argparse.Namespace) -> object:
    """Make a version the current one and follow the job that writes its suggestions; do nothing when it is.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``, ``current``, ``no_wait``).

    Returns:
        The job when there is one and it ended (as queued with ``--no-wait``), else the answer of
        ``POST /api/projects/{id}/types/{type}/models/{n}/current``; the answer of ``GET`` marked
        ``already`` (and no ``POST``) when the version is the current one.
    """
    base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(resolve_type(transport, args))}"
    path = f"{base}/models/{args.current}/current"
    now = transport.call("GET", f"{base}/models/current")
    if isinstance(now, dict) and now.get("current") == args.current:
        return {**now, "already": True}
    answer = transport.call("POST", path, {})
    job = answer.get("job") if isinstance(answer, dict) else None
    if not isinstance(job, dict):
        return answer
    return job if args.no_wait else wait_for_job(transport, job)


def start_suggest(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the prediction of the current version (the newest while none is current) and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``, ``device``, ``no_wait``).

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    body: dict[str, object] = {"device": args.device} if args.device else {}
    base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(resolve_type(transport, args))}"
    job = transport.call("POST", f"{base}/predict", body)
    return job if args.no_wait else wait_for_job(transport, job)


def list_versions(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the versions of a type.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``).

    Returns:
        The answer of ``GET /api/projects/{id}/types/{type}/models``.
    """
    base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(resolve_type(transport, args))}"
    return transport.call("GET", f"{base}/models")


def estimate_text(estimate: dict[str, Any] | float) -> str:
    """Write a value with its interval.

    Args:
        estimate: ``value``, ``low`` and ``high``, or a plain number (a set with several classes
            per image has no interval).

    Returns:
        For example ``0.91 (0.86-0.94)``, or ``0.91`` for a plain number.
    """
    if not isinstance(estimate, dict):
        return f"{estimate:.2f}"
    return f"{estimate['value']:.2f} ({estimate['low']:.2f}-{estimate['high']:.2f})"


def measure_text(measure: dict[str, Any] | None) -> str:
    """Write the headline measure of a version as Models > Versions shows it.

    Args:
        measure: the ``measure`` of the card.

    Returns:
        The measure with its interval and n (macro-F1, mAP50, mask mAP50, mIoU or the image AUROC by the
        type), or ``not measured``.
    """
    measure = measure or {}
    if measure.get("status") != "measured":
        return "not measured"
    images = measured_images(measure)
    if "auroc" in measure:
        normal, abnormal = measure.get("normal"), measure.get("abnormal")
        return f"AUROC {estimate_text(measure['auroc'])}, n {normal} Normal, {abnormal} abnormal"
    if measure.get("multi_label") and "micro_f1" in measure:
        return f"micro-F1 {estimate_text(measure['micro_f1'])}, n {images}"
    for key in ("macro_f1", "map50", "miou"):
        if measure.get(key):
            return f"{METRIC_NAMES[key]} {estimate_text(measure[key])}, n {images}"
    return "not measured"


def version_cells(
    card: dict[str, Any], current: int | None, suggesting: int | None = None
) -> tuple[str, ...]:
    """Split a version into the cells of its line.

    Args:
        card: the card of the version, as the API gives it.
        current: the number of the current version, or None when none was chosen.
        suggesting: the number of the version that writes the suggestions (the newest while none was
            chosen), or None when there is none.

    Returns:
        ``m<number>`` (as the app names it), the family, the local date and minute it was made and its
        measure, with ``current`` after the measure for the chosen version, ``current (newest, not
        pinned)`` for the version that suggests while none was chosen, as the screens call it, and
        ``without model files`` for a version imported without the files of its model (it cannot suggest
        nor be exported).
    """
    measure = measure_text(card.get("measure"))
    if card.get("number") == current:
        measure += "  current"
    elif current is None and suggesting is not None and card.get("number") == suggesting:
        measure += "  current (newest, not pinned)"
    if card.get("model_files_missing"):
        measure += "  without model files"
    created = card.get("created")
    return (
        f"m{card.get('number')}",
        str(card.get("family") or "-"),
        local_time(created) if created else "-",
        measure,
    )


def current_text(result: object) -> str:
    """Write the answer of ``versions --current``.

    Args:
        result: the job that followed, or the answer of the route when no job was needed.

    Returns:
        The end of the job, ``m<number> is current.``, or ``m<number> is already current.``.
    """
    assert isinstance(result, dict)
    if "kind" in result:
        return job_text(result)
    return f"m{result.get('current')} is {'already ' if result.get('already') else ''}current."


def versions_text(result: object) -> str:
    """Write the versions of a type.

    Args:
        result: the answer of the models route.

    Returns:
        A header and one line per version in columns, newest first, the version that writes the
        suggestions marked; ``No versions.`` when there is none.
    """
    assert isinstance(result, dict)
    current, suggesting = result.get("current"), result.get("suggesting")
    rows = [version_cells(card, current, suggesting) for card in result["models"]]
    return columns_text([HEADER, *rows]) if rows else "No versions."


def run(args: argparse.Namespace) -> int:
    """Run ``versions`` or ``suggest``.

    Args:
        args: the parsed options.

    Returns:
        The exit code; 2, as for a wrong option, for ``versions --no-wait`` without ``--current``: only the
        job of making a version current can be left running.
    """
    if args.command == "suggest":
        return run_command(args, start_suggest, job_text)
    if args.no_wait and args.current is None:
        print("continuous-learning versions: error: --no-wait needs --current", file=sys.stderr)
        return 2
    if args.current is not None:
        return run_command(args, make_current, current_text)
    return run_command(args, list_versions, versions_text)
