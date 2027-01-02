"""``continuous-learning export``: write a project, its training set or a version (ONNX) to a new folder."""

import argparse
import sys

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.results_cmd import export_results, results_text
from continuous_learning.cli_api.runner import (
    TYPE_HELP,
    add_no_wait_option,
    id_segment,
    positive_number,
    project_options,
    resolve_type,
    run_command,
    typed_id,
    typed_path,
)
from continuous_learning.cli_api.transport import Transport
from continuous_learning.data.formats import boxes as box_formats

# the boxes formats, the two only masks have (data.formats.shapes loads numpy: not read here), then the
# formats of the tracks of one video (``track_files.TRACK_FORMATS``)
EXPORT_FORMATS = (*box_formats.FORMATS, "masks", "mask_classes", "mot", "cvat_video")
# the count of the export result for the images kept to measure left out (``held_back.LEFT_OUT_KEY``),
# read as text so --help and the other commands never load the labeling code and numpy
LEFT_OUT_KEY = "kept_to_measure_left_out"
UNCONFIRMED_KEY = "not_confirmed_left_out"  # objects of a track nobody confirmed (``plan.UNCONFIRMED_KEY``)
SHARE_TOTAL = 100
# the options only one kind of export reads: the name of each in the parsed options, then of the one it needs
NEEDS_ANOTHER = (
    ("tag", "results"),
    ("train", "training_set"),
    ("val", "training_set"),
    ("test", "training_set"),
    ("seed", "training_set"),
    ("no_stratify", "training_set"),
    ("no_group", "training_set"),
    ("measure", "training_set"),
)
# the options of the split of a training set that are sent as given (the server has the defaults)
SPLIT_NUMBERS = ("train", "val", "test", "seed")
# the options of the export of the images and their labels, each with the other kinds that also read it;
# then the other kinds of export
DATASET_ONLY = (
    ("scope", ()),
    ("layout", ()),
    ("task", ("results",)),
    ("reference", ("training_set",)),
    ("format", ("training_set",)),
    ("output", ("training_set",)),
    ("video", ()),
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
            "masks or mask_classes (default: coco); the frames of one video with the tracks of their "
            "boxes (with --video): mot or cvat_video"
        ),
    )
    export.add_argument(
        "--video",
        default=None,
        type=typed_id,
        help="the id of the video of mot or cvat_video (an export without it lists the ids)",
    )
    export.add_argument("--type", default=None, type=typed_id, help=TYPE_HELP)
    export.add_argument(
        "--reference",
        action="store_true",
        help=(
            "also export the images kept to measure, left out otherwise: in a format with the boxes or "
            "shapes of their reference; for classes in class folders under reference/<class>/, in the CSV "
            "with reference_class_id and reference_class_name"
        ),
    )
    add_split_options(export)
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
        "--task",
        type=positive_number,
        default=None,
        metavar="N",
        help="only the images of task N (an export of the labels, or with --results)",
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


def add_split_options(export: argparse.ArgumentParser) -> None:
    """Add the options of the split of ``--training-set``, with the names and defaults of the dialog.

    Args:
        export: the parser of ``export``.
    """
    split = export.add_argument_group("training set split (with --training-set)")
    for name, default in (("train", 70), ("val", 15), ("test", 15)):
        split.add_argument(
            f"--{name}",
            type=share,
            default=None,
            metavar="PERCENT",
            help=f"share of the images in {name}, the three adding up to 100 (default: {default})",
        )
    split.add_argument(
        "--seed",
        type=non_negative,
        default=None,
        metavar="N",
        help="seed of the split (default: the seed of the project)",
    )
    split.add_argument(
        "--no-stratify", action="store_true", help="do not spread each class by the shares (default: spread)"
    )
    split.add_argument(
        "--no-group",
        action="store_true",
        help="do not keep near-copies and the images of one import batch in one part (default: keep)",
    )
    split.add_argument(
        "--measure",
        action="store_true",
        help="include the images kept to measure, in test only (the same as --reference here)",
    )


def share(text: str) -> int:
    """Read a share of the split.

    Args:
        text: the text typed.

    Returns:
        The whole number, 0 to 100.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number from 0 to 100.
    """
    if text.isdigit() and int(text) <= SHARE_TOTAL:
        return int(text)
    raise argparse.ArgumentTypeError(f"{text!r} is not a share from 0 to 100")


def non_negative(text: str) -> int:
    """Read a seed.

    Args:
        text: the text typed.

    Returns:
        The whole number.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number of 0 or more.
    """
    if text.isdigit():
        return int(text)
    raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of 0 or more")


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
        resolve_type(transport, args)
        return export_results(transport, args)
    if args.model is not None:
        kind = resolve_type(transport, args)
        base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(kind)}"
        route = f"{base}/models/{args.model}/export"
        job = transport.call("POST", route, {"folder": folder})
    elif args.training_set:
        resolve_type(transport, args)
        left_out = 0 if args.no_wait else measure_left_out(transport, args)
        job = transport.call(
            "POST", f"/api/projects/{id_segment(args.project)}/export/training-set", training_body(args)
        )
        job = job if args.no_wait else wait_for_job(transport, job)
        return with_left_out(job, left_out)
    else:
        job = transport.call("POST", f"/api/projects/{id_segment(args.project)}/export", dataset_body(args))
    return job if args.no_wait else wait_for_job(transport, job)


def training_body(args: argparse.Namespace) -> dict[str, object]:
    """Build the body of the export of a training set.

    Args:
        args: the parsed options.

    Returns:
        ``folder``, the ``type``, ``format`` and ``output`` that were given and the split as given (``train``,
        ``val``, ``test``, ``seed``, ``stratify`` and ``group`` when turned off, ``measure`` when asked
        with ``--measure`` or ``--reference``); what is not given is the default of the dialog.
    """
    body: dict[str, object] = {"folder": str(args.folder.resolve())}
    for name in ("type", "format", "output", *SPLIT_NUMBERS):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    body.update(split_switches(args))
    return body


def split_switches(args: argparse.Namespace) -> dict[str, bool]:
    """Give the yes or no choices of the split that differ from the default.

    Args:
        args: the parsed options.

    Returns:
        ``stratify`` and ``group`` as False when turned off, ``measure`` as True when asked.
    """
    switches: dict[str, bool] = {}
    if args.no_stratify:
        switches["stratify"] = False
    if args.no_group:
        switches["group"] = False
    if args.measure or args.reference:
        switches["measure"] = True
    return switches


def measure_left_out(transport: Transport, args: argparse.Namespace) -> int:
    """Count the images kept to measure that a training set without them leaves out.

    Args:
        transport: the connection to the API.
        args: the parsed options (``type`` is set).

    Returns:
        How many images more the same split has when it includes them; 0 when it includes them.
    """
    if args.measure or args.reference:
        return 0
    route = f"/api/projects/{id_segment(args.project)}/export/split-preview"
    body = {**training_body(args), "measure": False}
    for name in ("folder", "format", "output"):
        body.pop(name, None)
    without = split_images(transport.call("POST", route, body))
    return split_images(transport.call("POST", route, {**body, "measure": True})) - without


def split_images(preview: object) -> int:
    """Add up the images of the parts of a split preview.

    Args:
        preview: the answer of the preview.

    Returns:
        The images in train, val and test.
    """
    parts = preview.get("parts", {}) if isinstance(preview, dict) else {}
    return sum(int(part.get("images", 0)) for part in parts.values() if isinstance(part, dict))


def with_left_out(job: object, left_out: int) -> object:
    """Put the count of images kept to measure left out in the result of the job, as a plain export has it.

    Args:
        job: the job that ended (or as queued).
        left_out: the images kept to measure the training set did not include.

    Returns:
        The same job.
    """
    result = job.get("result") if isinstance(job, dict) else None
    if left_out and isinstance(result, dict):
        counts = result.setdefault("counts", {})
        if isinstance(counts, dict):
            counts[LEFT_OUT_KEY] = left_out
    return job


def dataset_body(args: argparse.Namespace) -> dict[str, object]:
    """Build the body of the export of a project.

    Args:
        args: the parsed options.

    Returns:
        ``folder``, ``scope`` (``all`` when not given), ``reference`` and the ``layout``, ``format``,
        ``type``, ``output``, ``task`` and ``video`` that were given (the server refuses an option the type
        does not read, and a task the project does not have).
    """
    body: dict[str, object] = {
        "folder": str(args.folder.resolve()),
        "scope": args.scope or "all",
        "reference": args.reference,
    }
    for name in ("layout", "format", "type", "output", "task", "video"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    return body


def export_text(job: object) -> str:
    """Write the end of an export, with the images kept to measure it left out.

    Args:
        job: the job that ended.

    Returns:
        The line of ``job_text``, then when the export left images kept to measure out a line that says how
        many and that ``--reference`` exports them, and when it left objects of a track nobody confirmed out
        a line that says how many and that ``mot`` and ``cvat_video`` keep them; for the answers, the line of
        ``results_text``.
    """
    line = job_text(job)
    assert isinstance(job, dict)
    answers = results_text(job)
    if answers:
        return f"{line}\n{answers}"
    result = job.get("result")
    counts = result.get("counts", {}) if isinstance(result, dict) else {}
    left_out = counts.get(LEFT_OUT_KEY, 0) if isinstance(counts, dict) else 0
    unconfirmed = counts.get(UNCONFIRMED_KEY, 0) if isinstance(counts, dict) else 0
    lines = [line]
    if left_out == 1:
        lines.append("1 image kept to measure was left out; --reference exports it too.")
    elif left_out:
        lines.append(f"{left_out} images kept to measure were left out; --reference exports them too.")
    if unconfirmed:
        what = "1 object" if unconfirmed == 1 else f"{unconfirmed} objects"
        lines.append(f"{what} of a track nobody confirmed left out; mot and cvat_video keep them, marked.")
    return "\n".join(lines)


def option_without_its_export(args: argparse.Namespace) -> str | None:
    """Find an option that the kind of export asked does not read, so it is not dropped without a word.

    Args:
        args: the parsed options.

    Returns:
        What to tell the person (for example ``--task needs --results``), or None when every option is read.
    """
    for name, needs in NEEDS_ANOTHER:
        if given(args, name) and not getattr(args, needs):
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
