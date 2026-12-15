"""``continuous-learning learn`` and ``measure``: a learn round and the measure of a version."""

import argparse

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.runner import project_options, run_command
from continuous_learning.cli_api.transport import Transport

DEFAULT_TYPE = "classification"
TRAINED_FAMILIES = {  # boxes and shapes learn through a training job (``POST .../train``), with a family
    "detection": ("det-matching-ntt", "tiny-vits14"),
    "segmentation": ("ins-matching-ntt", "tiny-vits14"),
}
MEASURE_TYPE = "detection"  # a learn round of classification measures itself; this is for boxes and shapes


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``learn`` and ``measure``.

    Args:
        commands: the sub-parsers of the program.
    """
    learn = commands.add_parser(
        "learn",
        parents=project_options(),
        help="run a learn round on the labeled images of a project",
        description=(
            "Learn from the examples of a type. It adds a version; it never makes one current. "
            "Boxes (detection) and shapes (segmentation) learn with a family, by default the smallest "
            "one that matches by example."
        ),
    )
    learn.add_argument("--type", default=DEFAULT_TYPE, help=f"annotation type (default: {DEFAULT_TYPE})")
    learn.add_argument("--device", default=None, help="auto, cpu, mps or cuda:N (default: auto)")
    learn.add_argument("--family", default=None, help="family id for detection or segmentation")
    learn.add_argument("--variant", default=None, help="variant of that family (default: its smallest)")
    learn.add_argument("--download", action="store_true", help="agree to download the weights when needed")
    measure = commands.add_parser(
        "measure",
        parents=project_options(),
        help="measure a version again on the reference images",
        description="Measure a version again. No label, suggestion or current version changes.",
    )
    measure.add_argument("--model", type=int, required=True, metavar="N", help="the version number")
    measure.add_argument(
        "--type",
        default=MEASURE_TYPE,
        help=f"detection or segmentation (default: {MEASURE_TYPE}); classification measures itself in learn",
    )
    measure.add_argument("--device", default=None, help="auto, cpu, mps or cuda:N (default: auto)")
    for sub in (learn, measure):
        sub.add_argument(
            "--no-wait", action="store_true", help="queue the job and print it, do not follow it"
        )


def start_learn(transport: Transport, args: argparse.Namespace) -> object:
    """Queue a learn round and follow its jobs (a training for boxes and shapes, else embedding, learning).

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    body: dict[str, object] = {"consent": args.download}
    if args.device:
        body["device"] = args.device
    route = "learn"
    if args.type in TRAINED_FAMILIES:
        route = "train"
        family, variant = TRAINED_FAMILIES[args.type]
        body["family"] = args.family or family
        body["variant"] = args.variant or (variant if not args.family else None)
    job = transport.call("POST", f"/api/projects/{args.project}/types/{args.type}/{route}", body)
    return job if args.no_wait else wait_for_job(transport, job)


def start_measure(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the measure of a version and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    body: dict[str, object] = {"device": args.device} if args.device else {}
    path = f"/api/projects/{args.project}/types/{args.type}/models/{args.model}/measure"
    job = transport.call("POST", path, body)
    return job if args.no_wait else wait_for_job(transport, job)


def run(args: argparse.Namespace) -> int:
    """Run ``learn`` or ``measure``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    if args.command == "measure":
        return run_command(args, start_measure, job_text)
    return run_command(args, start_learn, job_text)
