"""``continuous-learning export``: write a project, its training set or a version (ONNX) to a new folder."""

import argparse
import sys

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.results_cmd import export_results, results_text
from continuous_learning.cli_api.runner import (
    add_no_wait_option,
    id_segment,
    positive_number,
    project_options,
    run_command,
    typed_path,
)
from continuous_learning.cli_api.transport import Transport
from continuous_learning.data.export.held_back import LEFT_OUT_KEY
from continuous_learning.data.formats import boxes as box_formats

# the boxes formats, then the two only masks have (data.formats.shapes loads numpy: not read here)
EXPORT_FORMATS = (*box_formats.FORMATS, "masks", "mask_classes")
# the options only one kind of export reads: the name of each in the parsed options, then of the one it needs
NEEDS_ANOTHER = (("task", "results"), ("tag", "results"))
# the options of the export of the images and their labels, each with the other kinds that also read it;
# then the other kinds of export
DATASET_ONLY = (
    ("scope", ()),
    ("layout", ()),
    ("reference", ()),
    ("format", ("training_set",)),
    ("output", ("training_set",)),
)
OTHER_KINDS = ("model", "training_set", "results", "run_on")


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
    export.add_argument("folder", type=typed_path, help="the new or empty folder to write to")
    export.add_argument("--scope", choices=("all", "labeled"), help="images to write (default: all)")
    export.add_argument(
        "--layout", choices=("folders", "csv"), help="class folders or a CSV (default: folders)"
    )
    export.add_argument(
        "--format",
        choices=EXPORT_FORMATS,
        default=None,
        help=(
            "boxes: coco, yolo, cvat, voc or labelme; polygons and masks: coco, yolo, cvat, labelme, "
            "masks or mask_classes (default: coco)"
        ),
    )
    export.add_argument("--type", default=None, help="annotation type (default: the first of the project)")
    export.add_argument(
        "--reference",
        action="store_true",
        help=(
            "also export what was kept to measure: the boxes or shapes of a format, or the images of "
            "classes (in class folders under reference/<class>/; in the CSV with reference_class_id and "
            "reference_class_name)"
        ),
    )
    what = export.add_mutually_exclusive_group()
    what.add_argument(
        "--model",
        type=positive_number,
        default=None,
        metavar="N",
        help="export version N of --type to ONNX instead",
    )
    what.add_argument(
        "--training-set",
        action="store_true",
        help=(
            "export the labeled images of --type that learning uses (not the labels accepted in a batch nor"
            " the images in progress) split into train, val and test instead"
        ),
    )
    what.add_argument(
        "--results",
        action="store_true",
        help="export the model's answers of --type instead: results.csv and results.json, COCO for objects",
    )
    export.add_argument(
        "--task", type=int, default=None, metavar="N", help="only the images of task N (needs --results)"
    )
    export.add_argument("--tag", default=None, help="only the images with this tag (needs --results)")
    export.add_argument(
        "--run-on",
        type=typed_path,
        default=None,
        metavar="IMAGES",
        help="--results: import this folder into a new task, answer its images and export their answers",
    )
    export.add_argument(
        "--output",
        choices=("semantic", "instance"),
        default=None,
        help="polygons and masks: each object (instance) or the class of each pixel (semantic); default: "
        "semantic for a training set and for mask_classes, else instance",
    )
    add_no_wait_option(export)


def export_project(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the export of the project, its training set, a version (``--model``) or answers (``--results``).

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    folder = str(args.folder.resolve())
    if args.results or args.run_on is not None:
        args.type = args.type or first_type(transport, args.project)
        return export_results(transport, args)
    if args.model is not None:
        kind = args.type or first_type(transport, args.project)
        base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(kind)}"
        route = f"{base}/models/{args.model}/export"
        job = transport.call("POST", route, {"folder": folder})
    elif args.training_set:
        job = transport.call(
            "POST", f"/api/projects/{id_segment(args.project)}/export/training-set", training_body(args)
        )
    else:
        job = transport.call("POST", f"/api/projects/{id_segment(args.project)}/export", dataset_body(args))
    return job if args.no_wait else wait_for_job(transport, job)


def first_type(transport: Transport, project_id: str) -> str:
    """Give the first annotation type of a project, the one ``--model`` exports from by default.

    Args:
        transport: the connection to the API.
        project_id: the project.

    Returns:
        The id of the type.
    """
    project = transport.call("GET", f"/api/projects/{id_segment(project_id)}")
    assert isinstance(project, dict)
    return str(project["types"][0])


def training_body(args: argparse.Namespace) -> dict[str, object]:
    """Build the body of the export of a training set.

    Args:
        args: the parsed options.

    Returns:
        ``folder`` and the ``type``, ``format`` and ``output`` that were given; the split is the default.
    """
    body: dict[str, object] = {"folder": str(args.folder.resolve())}
    for name in ("type", "format", "output"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    return body


def dataset_body(args: argparse.Namespace) -> dict[str, object]:
    """Build the body of the export of a project.

    Args:
        args: the parsed options.

    Returns:
        ``folder``, ``scope`` (``all`` when not given), ``reference`` and the ``layout``, ``format``,
        ``type`` and ``output`` that were given (the server refuses an option the type does not read).
    """
    body: dict[str, object] = {
        "folder": str(args.folder.resolve()),
        "scope": args.scope or "all",
        "reference": args.reference,
    }
    for name in ("layout", "format", "type", "output"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    return body


def export_text(job: object) -> str:
    """Write the end of an export, with the labeled images kept to measure it left out.

    Args:
        job: the job that ended.

    Returns:
        The line of ``job_text`` and, when the scope ``labeled`` left images kept to measure out, a line that
        says how many and that ``--reference`` exports them; for the answers, the line of ``results_text``.
    """
    line = job_text(job)
    assert isinstance(job, dict)
    answers = results_text(job)
    if answers:
        return f"{line}\n{answers}"
    result = job.get("result")
    counts = result.get("counts", {}) if isinstance(result, dict) else {}
    left_out = counts.get(LEFT_OUT_KEY, 0) if isinstance(counts, dict) else 0
    if not left_out:
        return line
    if left_out == 1:
        return f"{line}\n1 labeled image kept to measure was left out; --reference exports it too."
    return f"{line}\n{left_out} labeled images kept to measure were left out; --reference exports them too."


def option_without_its_export(args: argparse.Namespace) -> str | None:
    """Find an option that the kind of export asked does not read, so it is not dropped without a word.

    Args:
        args: the parsed options.

    Returns:
        What to tell the person (for example ``--task needs --results``), or None when every option is read.
    """
    for name, needs in NEEDS_ANOTHER:
        if getattr(args, name) is not None and not getattr(args, needs):
            return f"--{flag(name)} needs --{flag(needs)}"
    kind = next((name for name in OTHER_KINDS if given(args, name)), None)
    for name, also_read_by in DATASET_ONLY:
        if kind and kind not in also_read_by and given(args, name):
            return f"--{flag(name)} cannot go with --{flag(kind)}"
    return None


def given(args: argparse.Namespace, name: str) -> bool:
    """Tell whether an option was typed (a flag is ``False`` and a value ``None`` when it was not).

    Args:
        args: the parsed options.
        name: the name of the option in the parsed options.

    Returns:
        True when it was given.
    """
    value = getattr(args, name)
    return value is not None and value is not False


def flag(name: str) -> str:
    """Write the name of an option as it is typed.

    Args:
        name: the name of the option in the parsed options (``training_set``).

    Returns:
        The option without its dashes (``training-set``).
    """
    return name.replace("_", "-")


def run(args: argparse.Namespace) -> int:
    """Run ``export``.

    Args:
        args: the parsed options.

    Returns:
        The exit code; 2, as for a wrong option, when an option needs another one that was not given.
    """
    misplaced = option_without_its_export(args)
    if misplaced:
        print(f"continuous-learning export: error: {misplaced}", file=sys.stderr)
        return 2
    return run_command(args, export_project, export_text)
