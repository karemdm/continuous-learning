"""``continuous-learning import``: images, video frames, a folder or CSV of classes, boxes, shapes, tracks."""

import argparse
import sys
from typing import Any

from continuous_learning.cli_api.jobs import imported_nothing, job_text, wait_for_job
from continuous_learning.cli_api.runner import (
    add_no_wait_option,
    common_options,
    id_segment,
    positive_number,
    project_options,
    run_command,
    typed_id,
    typed_path,
)
from continuous_learning.cli_api.transport import Transport
from continuous_learning.core.errors_data import FolderHasNoImage
from continuous_learning.data.formats import boxes as box_formats
from continuous_learning.labeling.classes.constants import IMAGE_CLASS_TYPES

KINDS = {
    "images": "/images/import-folder",
    "video": "/images/import-video",
    "labeled": "/labeled-import/folder",
    "csv": "/labeled-import/csv",
    "boxes": "/labeled-import/boxes",
    "shapes": "/labeled-import/shapes",
    "tracks": "/labeled-import/tracks",
}
FOLDER_KINDS = ("images", "labeled")  # the kinds that import a folder of images
SHAPE_FORMATS = ("coco", "yolo", "cvat", "masks", "labelme")  # not data.formats.shapes: it loads numpy
FOLDER_FORMATS = ("yolo", "masks")  # formats whose class names come from a file next to the labels
NO_NAMES = (
    "No classes.txt or data.yaml was found in the folder, its labels folder or its parent: the classes are "
    "named by their number. Add the file and import again, or rename the classes in Settings."
)
DELIMITERS = {",": ",", ";": ";", "tab": "\t"}  # what --delimiter says, and what the route reads
SHAPE_TYPE = "segmentation"  # the route of shapes needs the type: the one segmentation type there is
APPLY_ONLY = ("purpose", "conflicts", "unclassified")  # options of the apply that the preview does not read
UNCLASSIFIED_DEFAULT = {"labeled": "skip", "csv": "import"}  # as the app starts them: a CSV keeps its rows
CLASS_KINDS = ("labeled", "csv")  # the kinds that choose a type with --type: boxes and shapes have one each
NO_PREVIEW = ("images", "video")  # the kinds that import at once, with no classes to map first
NO_IMAGES = ("tracks",)  # the kinds that add no image: no task, no purpose, no conflict
VIDEO_OPTIONS = ("every_frames", "every_seconds", "start", "end", "max_frames")
DESCRIPTIONS = {
    "images": "Nothing is deleted. An image already in the project is skipped.",
    "video": "Nothing is deleted. An image already in the project is skipped.",
    "labeled": "Nothing is deleted. A label that differs is kept unless --on-conflict replace.",
    "tracks": "No image is added: the boxes of each frame the file gives boxes replace the ones it has.",
}
BOX_TYPE_HELP = "the annotation type of boxes the boxes go to (default: detection)"


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``import`` with ``images``, ``video``, ``labeled``, ``csv``, ``boxes``, ``shapes`` and ``tracks``.

    Args:
        commands: the sub-parsers of the program.
    """
    imports = commands.add_parser(
        "import",
        parents=[common_options()],
        help="import images, video frames, a labeled dataset, boxes, shapes or tracks into a project",
    )
    kinds = imports.add_subparsers(dest="kind", metavar="kind", required=True)
    helps = {
        "images": "every image of a folder, with no labels",
        "video": "frames of a video as images, with no labels (needs the video extra)",
        "labeled": "a folder whose subfolders are the classes (the classes the preview proposes)",
        "csv": "the files a CSV lists with their classes (several classes per image joined by ; in a"
        " multi-label project)",
        "boxes": "boxes from COCO, YOLO, CVAT XML, Pascal VOC or LabelMe (the classes the preview proposes)",
        "shapes": "polygons and masks from COCO, YOLO-seg, CVAT XML, LabelMe or mask PNG files (the classes"
        " the preview proposes)",
        "tracks": "the boxes and tracks of a video from MOT or CVAT for video, onto the frames of the video"
        " of the project with the same name and frame count (the classes the preview proposes)",
    }
    paths = {
        "images": "the folder of the images",
        "video": "the video file",
        "labeled": "the folder whose subfolders are the classes",
        "csv": "the CSV file",
        "boxes": "the file or folder of the annotations",
        "shapes": "the file or folder of the annotations",
        "tracks": "the CVAT for video XML or its export folder, or the MOT sequence (its gt folder, gt.txt or"
        " seqinfo.ini)",
    }
    for kind, text in helps.items():
        sub = kinds.add_parser(
            kind,
            parents=project_options(True),
            help=text,
            description=f"Import {text}. {DESCRIPTIONS.get(kind, DESCRIPTIONS['labeled'])}",
        )
        sub.add_argument("path", type=typed_path, help=paths[kind])
        add_no_wait_option(sub)
        if kind in NO_IMAGES:
            add_kind_options(sub, kind)
            continue
        sub.add_argument(
            "--task-name", default=None, metavar="NAME", help="name of the new task (default: Task <n>)"
        )
        sub.add_argument(
            "--job-size",
            type=positive_number,
            default=None,
            metavar="N",
            help="images per job (default: one job)",
        )
        if kind == "csv":
            add_csv_options(sub)
        add_kind_options(sub, kind)


def add_kind_options(sub: argparse.ArgumentParser, kind: str) -> None:
    """Add the options only some kinds of ``import`` take.

    Args:
        sub: the parser of one kind.
        kind: ``images``, ``video``, ``labeled``, ``csv``, ``boxes``, ``shapes`` or ``tracks``.
    """
    if kind == "video":
        add_video_options(sub)
    if kind in NO_IMAGES:
        sub.add_argument("--type", default=None, type=typed_id, help=BOX_TYPE_HELP)
        return
    if kind == "boxes":
        sub.add_argument(
            "--format",
            choices=box_formats.FORMATS,
            default=None,
            help="the format of the source (default: detect from the path)",
        )
        sub.add_argument(
            "--polygons-as-boxes",
            action="store_true",
            help="read each YOLO-seg polygon as the smallest box around it (else polygons are refused)",
        )
    if kind == "shapes":
        sub.add_argument(
            "--format",
            choices=SHAPE_FORMATS,
            default=None,
            help="the format of the source (default: detect from the path)",
        )
    if kind in ("boxes", "shapes"):
        sub.add_argument(
            "--images-folder",
            type=typed_path,
            default=None,
            metavar="FOLDER",
            help="the folder of the images",
        )
    if kind not in NO_PREVIEW:
        sub.add_argument(
            "--purpose",
            choices=("teach_some", "measure_all", "teach_all"),
            default=None,
            help="what the labels are for (default: teach_some: a few per class teach, the rest measure)",
        )
    if kind not in NO_PREVIEW:
        sub.add_argument(
            "--on-conflict",
            choices=("keep", "replace"),
            default=None,
            help="an image that already has a different label keeps it, or takes the imported one"
            " (default: keep)",
        )
    if kind in CLASS_KINDS:
        sub.add_argument(
            "--unclassified",
            choices=("skip", "import"),
            default=None,
            help="the files (rows of the CSV) with no class: skip them, or import them without a label"
            f" (default: {UNCLASSIFIED_DEFAULT[kind]})",
        )
        sub.add_argument(
            "--type",
            choices=sorted(IMAGE_CLASS_TYPES),
            default=None,
            help="annotation type the classes go to (default: classification)",
        )


def add_video_options(sub: argparse.ArgumentParser) -> None:
    """Add the options that choose the frames of a video: the step, the range and the cap.

    Args:
        sub: the parser of ``import video``.
    """
    step = sub.add_mutually_exclusive_group()
    step.add_argument(
        "--every-frames",
        type=positive_number,
        default=None,
        metavar="N",
        help="take one frame every N frames",
    )
    step.add_argument(
        "--every-seconds",
        type=positive_seconds,
        default=None,
        metavar="S",
        help="take one frame every S seconds (default: 1)",
    )
    sub.add_argument(
        "--start", type=seconds_value, default=None, metavar="S", help="first second to take (default: 0)"
    )
    sub.add_argument(
        "--end",
        type=positive_seconds,
        default=None,
        metavar="S",
        help="last second to take (default: the end)",
    )
    sub.add_argument(
        "--keep-similar",
        action="store_true",
        help="keep the frames that look almost the same as the one before (by default they are skipped)",
    )
    sub.add_argument(
        "--max-frames",
        type=positive_number,
        default=None,
        metavar="N",
        help="the most frames to take, spread over the range (default: 1000)",
    )


def seconds_value(text: str) -> float:
    """Read a time in seconds, 0 or more.

    Args:
        text: the value typed.

    Returns:
        The seconds.

    Raises:
        argparse.ArgumentTypeError: if it is not a number of 0 or more.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text}") from None
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text}")
    return value


def positive_seconds(text: str) -> float:
    """Read a time in seconds, more than 0.

    Args:
        text: the value typed.

    Returns:
        The seconds.

    Raises:
        argparse.ArgumentTypeError: if it is not a number above 0.
    """
    value = seconds_value(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be more than 0: {text}")
    return value


def add_csv_options(sub: argparse.ArgumentParser) -> None:
    """Add the options that read a CSV: the columns, the delimiter and the prefix of the file names.

    Args:
        sub: the parser of ``import csv``.
    """
    sub.add_argument(
        "--file-column", default=None, metavar="COLUMN", help="the column of the file names (default: file)"
    )
    sub.add_argument(
        "--class-column",
        default=None,
        metavar="COLUMN",
        help="the column of the classes (default: class_name or class)",
    )
    sub.add_argument(
        "--delimiter",
        choices=tuple(DELIMITERS),
        default=None,
        metavar='{",",";",tab}',
        help="the separator of the columns (default: detected)",
    )
    sub.add_argument(
        "--strip-prefix",
        action="store_true",
        help="drop the prefix every class name shares (MT_ in MT_Crack, MT_Free) from the names",
    )


def body_of(args: argparse.Namespace) -> dict[str, object]:
    """Build the body of the route from the options.

    Args:
        args: the parsed options.

    Returns:
        ``path``, ``unclassified`` for a kind with classes (the default of the app when not given) and the
        options that were given (``--on-conflict`` as ``conflicts``).
    """
    body: dict[str, object] = {"path": str(args.path.resolve())}
    if args.kind == "shapes":
        body["type"] = SHAPE_TYPE
    for name in (
        "task_name",
        "job_size",
        "format",
        "type",
        "purpose",
        "file_column",
        "class_column",
        *VIDEO_OPTIONS,
    ):
        value = getattr(args, name, None)
        if value is not None:
            body[name] = value
    if getattr(args, "keep_similar", False):
        body["skip_similar"] = False
    if getattr(args, "delimiter", None) is not None:
        body["delimiter"] = DELIMITERS[args.delimiter]
    for flag in ("strip_prefix", "polygons_as_boxes"):
        if getattr(args, flag, False):
            body[flag] = True
    if getattr(args, "on_conflict", None) is not None:
        body["conflicts"] = args.on_conflict
    if args.kind in CLASS_KINDS:
        body["unclassified"] = args.unclassified or UNCLASSIFIED_DEFAULT[args.kind]
    if getattr(args, "images_folder", None) is not None:
        body["images_folder"] = str(args.images_folder.resolve())
    return body


def choices_of(preview: dict[str, Any]) -> list[dict[str, object]]:
    """Take the mapping the preview proposes for every name it found.

    Args:
        preview: the answer of the preview route (its ``groups``, or the ``names`` of a track file).

    Returns:
        One choice per group: the action, the class and the new name of its ``suggestion``.
    """
    return [
        {
            "name": group["name"],
            "action": group["suggestion"]["action"],
            "class_id": group["suggestion"]["class_id"],
            "new_name": group["suggestion"]["name"],
        }
        for group in preview.get("groups", preview.get("names", []))
    ]


def say_unclassified(body: dict[str, object], preview: dict[str, Any], kind: str) -> None:
    """Say, before the import, that the files with no class are skipped and how to import them.

    Args:
        body: the body of the apply (``unclassified`` is set for a kind with classes).
        preview: the answer of the preview route.
        kind: ``labeled``, ``csv``, ``boxes`` or ``shapes``.
    """
    count = preview.get("unclassified") or 0
    if body.get("unclassified") != "skip" or not count:
        return
    what = "rows" if kind == "csv" else "files"
    print(
        f"{count} {what} with no class will be skipped (--unclassified import adds them without a label).",
        file=sys.stderr,
    )


def start_import(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the import (after the preview, for a dataset with classes) and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.

    Raises:
        FolderHasNoImage: if the import of a folder (``images``, ``labeled``) ended with nothing to report (no
            image, no duplicate, no refused file; other files may have been ignored).
    """
    base = f"/api/projects/{id_segment(args.project)}"
    body = body_of(args)
    route = KINDS[args.kind]
    if args.kind not in NO_PREVIEW:
        preview = transport.call(
            "POST", f"{base}{route}/preview", {k: v for k, v in body.items() if k not in APPLY_ONLY}
        )
        body["choices"] = choices_of(preview)
        say_unclassified(body, preview, args.kind)
        if preview.get("format") in FOLDER_FORMATS and preview.get("names_file") is None:
            print(NO_NAMES, file=sys.stderr)
    job = transport.call("POST", base + route, body)
    if args.no_wait:
        return job
    job = wait_for_job(transport, job)
    if args.kind in FOLDER_KINDS and imported_nothing(job):
        raise FolderHasNoImage()  # an error, as in the app when nothing dropped is an image
    return job


def run(args: argparse.Namespace) -> int:
    """Run ``import images``, ``video``, ``labeled``, ``csv``, ``boxes``, ``shapes`` or ``tracks``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, start_import, job_text)
