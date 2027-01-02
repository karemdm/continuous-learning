"""Follow a job of the queue from the terminal: the same progress and errors the interface shows."""

import sys
import time
from typing import Any
from urllib.parse import quote

from continuous_learning.cli_api.transport import POLL_SECONDS, ApiError, Transport
from continuous_learning.core.config import chosen_language
from continuous_learning.core.errors import message, texts

FINISHED = ("done", "failed", "cancelled")
STATE_WORDS = {"queued": "waiting", "done": "done", "failed": "failed", "cancelled": "canceled"}
RESUMABLE_WORDS = {"cancelled": "paused", "failed": "interrupted"}  # the words of a job Resume can go on with


def state_word(job: dict[str, Any]) -> str:
    """Name the state of a job or a run as the app does.

    Args:
        job: a job (or a run) as the API gives it.

    Returns:
        ``paused`` for a cancelled one that kept its work (``resumable``), ``interrupted`` for a failed one
        the app stopped that Resume can go on with, else the word of its state.
    """
    if job.get("resumable") and job["state"] in RESUMABLE_WORDS:
        return RESUMABLE_WORDS[job["state"]]
    return str(STATE_WORDS.get(job["state"], job["state"]))


def kind_name(kind: str, params: dict[str, Any] | None = None) -> str:
    """Name a kind of job as the activity of the app does.

    Args:
        kind: the kind of the job, for example ``import_images``.
        params: the params of the job; ``extra`` names the component an installation or a removal is about,
            ``a``, ``b`` and ``model`` the versions a comparison or a making current is about, ``step_of``
            the action a step belongs to (a job that reads the images for a learning is named as the
            learning).

    Returns:
        The name of the activity, for example ``Importing images`` or ``Installing SAM 2.1``; the kind in
        words when the app has no name.
    """
    english = texts("en")
    kind = str((params or {}).get("step_of", kind))
    text = english.get(f"ui.activity.kind.{kind}")
    if not text:
        return kind.replace("_", " ").capitalize()
    params = params or {}
    extra = str(params.get("extra", ""))
    text = text.replace("{name}", english.get(f"ui.components.name.{extra}", extra))
    for key in ("a", "b", "model"):  # the versions a comparison or a making current is about
        text = text.replace("{" + key + "}", str(params.get(key, "")))
    return text


# The units a reader cannot tell from the step, so the line names them.
NAMED_UNITS = ("batches", "steps")


def progress_line(job: dict[str, Any], epoch: str = "") -> str:
    """Write the progress of a job in one line.

    Args:
        job: a job as ``GET /api/jobs/{id}`` gives it.
        epoch: where a training is, as ``epoch_text`` gives it; "" for a job that has no epochs.

    Returns:
        The name of the activity, then the state when it waits or ended, else the step and ``done of total``
        once the job counted a unit: ``Importing images: 12 of 16`` (``Learning and suggesting: 3 of 40
        batches`` when the unit is not told by the step). A step that counted none yet is named alone. The
        ``epoch`` of a training (``epoch 2 of 60``) comes first.
    """
    name = kind_name(job["kind"], job.get("params"))
    if job["state"] in STATE_WORDS:
        return f"{name}: {state_word(job)}"
    progress = job["progress"]
    parts = [epoch] if epoch else []
    if progress.get("phase"):
        phase = str(progress["phase"])
        text = texts("en").get(f"ui.activity.phase.{phase}") or phase.replace("_", " ")
        parts.append(text.replace("{found}", str(progress.get("done") or 0)))
    if progress.get("total") and progress.get("done"):
        unit = f" {progress['unit']}" if progress.get("unit") in NAMED_UNITS else ""
        parts.append(f"{progress['done']} of {progress['total']}{unit}")
    return f"{name}: {', '.join(parts)}" if parts else name


TRAINING = ("ml_train", "train")  # the kind of a training job and the phase of its epochs
EPOCH_PHASES = ("train", "validate")  # the phases that run inside an epoch


def read_run(transport: Transport, job: dict[str, Any]) -> dict[str, Any] | None:
    """Read the run of a training, with its history per epoch.

    Args:
        transport: the connection to the API.
        job: a running ``ml_train`` job.

    Returns:
        The run as ``GET .../runs/{job}`` gives it; None when it cannot be read.
    """
    project = quote(str(job.get("project")), safe="")
    kind = quote(str((job.get("params") or {}).get("type", "")), safe="")
    try:
        run = transport.call("GET", f"/api/projects/{project}/types/{kind}/runs/{job['id']}")
    except ApiError:
        return None
    return run if isinstance(run, dict) else None


def epoch_text(run: dict[str, Any], phase: object = "train") -> str:
    """Say which epoch a training is on, as the Models screen does.

    Args:
        run: the run of a training (``history``, ``epochs``, ``params``).
        phase: the phase of the job; an epoch is in the history when its validation begins.

    Returns:
        For example ``epoch 2 of 60`` (the one being run, of the most the training runs); "" before the number
        of epochs is known.
    """
    total = int(run.get("epochs") or (run.get("params") or {}).get("epochs") or 0)
    if total <= 0:
        return ""
    done = len(run.get("history") or [])
    return f"epoch {min(max(done + (phase != 'validate'), 1), total)} of {total}"


def extended_line(run: dict[str, Any]) -> str:
    """Say that a training runs more epochs than asked, as the Models screen does.

    A small project makes few optimiser steps per epoch, so a fine-tune of boxes or regions runs the epochs
    that reach its minimum of steps; its run log has them before the first epoch.

    Args:
        run: the run of the training, as ``read_run`` gives it.

    Returns:
        For example ``3 epochs asked; a small project runs 60 epochs to train enough``; "" when the epochs
        asked are run.
    """
    asked = int((run.get("params") or {}).get("epochs") or 0)
    epochs = int(run.get("epochs") or 0)
    if asked <= 0 or epochs <= asked:
        return ""
    unit = "epoch" if asked == 1 else "epochs"
    return f"{asked} {unit} asked; a small project runs {epochs} epochs to train enough"


def is_training(job: dict[str, Any]) -> bool:
    """Tell whether a job is a training that is running one of its epochs.

    Args:
        job: a job as ``GET /api/jobs/{id}`` gives it.

    Returns:
        True for a running ``ml_train`` job in the training or validating phase.
    """
    return (
        job["state"] == "running"
        and job["kind"] == TRAINING[0]
        and job["progress"].get("phase") in EPOCH_PHASES
    )


def wait_for_job(transport: Transport, job: dict[str, Any]) -> dict[str, Any]:
    """Poll a job until it ends, writing each change of its progress to stderr.

    A job that queues a next one when it ends (the embedding before a learning) is followed too; when it is a
    step of that action (``step_of``) its end is not written, since the action goes on under the same name. A
    training that runs more epochs than asked says so once, when its epochs begin.

    Args:
        transport: the connection to the API.
        job: the queued job, as the route answered.

    Returns:
        The last job that ran: the one that failed or was cancelled, else the last one of the chain. Its end
        is not written here: ``job_text`` writes it once, with the counts.
    """
    shown = ""
    told = False  # the epochs of a training were compared with the ones asked
    while True:
        job = transport.call("GET", f"/api/jobs/{job['id']}")
        assert isinstance(job, dict)
        following = (job.get("result") or {}).get("next_job") if job["state"] == "done" else None
        step = "step_of" in (job.get("params") or {})  # it goes on under the name of its action
        run = read_run(transport, job) if is_training(job) else None
        line = progress_line(job, epoch_text(run, job["progress"]["phase"]) if run else "")
        if line != shown and (job["state"] not in FINISHED or (following and not step)):
            print(line, file=sys.stderr)
            shown = line
        if run and not told and (job["kind"], job["progress"].get("phase")) == TRAINING:
            told = True
            extended = extended_line(run)
            if extended:
                print(extended, file=sys.stderr)
        if job["state"] in FINISHED:
            break
        time.sleep(POLL_SECONDS)
    if following:
        return wait_for_job(transport, {"id": following})
    return job


def job_failed(job: object) -> bool:
    """Tell whether a result is a job that did not end well.

    Args:
        job: what a command got (a job, or any other answer).

    Returns:
        True for a job that failed or was cancelled.
    """
    return isinstance(job, dict) and job.get("state") in ("failed", "cancelled")


# The words of each count: one, and more than one.
NOUNS = {
    "duplicates": ("duplicate", "duplicates"),
    "restored": ("restored", "restored"),
    "refused": ("refused", "refused"),
    "ignored": ("ignored", "ignored"),
    "unreadable": ("folder not read", "folders not read"),
    "masks": ("mask", "masks"),
    "masks_found": ("mask kept with its image", "masks kept with their images"),
    "labels": ("label", "labels"),
    "reference": ("kept to measure (not used to teach)", "kept to measure (not used to teach)"),
    "on_known": ("label on an image already in the project", "labels on images already in the project"),
    "boxes": ("box", "boxes"),
    "shapes": ("shape", "shapes"),
    "boxes_refused": ("box refused", "boxes refused"),
    "shapes_refused": ("shape refused", "shapes refused"),
    "classes": ("class made", "classes made"),
    "kept": ("kept its label", "kept their label"),
    "replaced": ("took the imported label", "took the imported label"),
    "in_import": ("listed twice", "listed twice"),
    "skipped": ("skipped", "skipped"),
    "similar": ("nearly equal frame skipped", "nearly equal frames skipped"),
    "missing": ("not found", "not found"),
}


def counted(parts: list[tuple[int, str]]) -> list[str]:
    """Write the counts that are not zero.

    Args:
        parts: each count with the key of its words in ``NOUNS`` (``(15, "duplicates")``).

    Returns:
        ``"15 duplicates"`` (``"1 duplicate"``) for each count above zero.
    """
    return [f"{count} {NOUNS[key][0 if count == 1 else 1]}" for count, key in parts if count]


def import_counts(result: dict[str, Any]) -> list[str]:
    """Write what an import did, as the report of the app says it.

    Args:
        result: the result of an ``import_images`` job.

    Returns:
        The images added (always), the video frames left out as nearly equal, the duplicates, restored,
        refused, ignored, folders not read and masks, then the labels, boxes and shapes set (all of them, with
        how many teach and how many are kept to
        measure), the boxes or shapes refused (``refused_lines`` gives the reasons), the classes made, the
        images that took the imported label instead of theirs, the images that kept a different label, the
        files listed twice,
        skipped or not found, each only when there are some.
    """
    counts = result.get("counts") or {}
    labels = result.get("labels") or {}
    refused = sum((labels.get("refused") or {}).values())
    only_labels = counts.get("added", 0) == 0 and counts.get("duplicates", 0) and labels.get("set", 0)
    parts = (
        counted([(labels.get("set", 0), "on_known")]) if only_labels else [f"{counts.get('added', 0)} added"]
    )
    parts += counted(
        [
            (counts.get(key, 0), key)
            for key in ("duplicates", "restored", "refused", "ignored", "unreadable")
            if not (only_labels and key == "duplicates")  # the images the labels went to, said above
        ]
    )
    parts += counted([((result.get("video") or {}).get("skipped", 0), "similar")])
    parts += counted([(counts.get("masks", 0), "masks_found")])
    parts += counted(
        [
            (0 if only_labels else labels.get("set", 0), "labels"),
            (labels.get("reference", 0), "reference"),
        ]
    )
    parts += _object_counts(labels)
    parts += counted(
        [
            (refused, "shapes_refused" if labels.get("shapes") else "boxes_refused"),
            (len(labels.get("classes_created") or []), "classes"),
            (labels.get("replaced", 0), "replaced"),
            (labels.get("kept", 0), "kept"),
            (labels.get("in_import", 0), "in_import"),
            (labels.get("skipped", 0), "skipped"),
            (labels.get("missing_count", 0), "missing"),
        ]
    )
    return parts


def _object_counts(labels: dict[str, Any]) -> list[str]:
    """Write the boxes or shapes an import set, with the share of the ones kept to measure.

    Args:
        labels: the ``labels`` of the result of an ``import_images`` job.

    Returns:
        ``"21 boxes"``, or ``"111 boxes (21 teach, 90 kept to measure)"`` when some were kept to measure, and
        the same for the shapes; nothing for a count of zero.
    """
    parts: list[str] = []
    for taught, kept, key in (
        (labels.get("boxes", 0), labels.get("reference_boxes", 0), "boxes"),
        (labels.get("objects", 0), labels.get("reference_objects", 0), "shapes"),
    ):
        text = counted([(taught + kept, key)])
        if text and kept:
            text = [f"{text[0]} ({taught} teach, {kept} kept to measure)"]
        parts += text
    return parts


SHOWN_FILES = 3  # the file names listed with each reason of a refusal


def refused_lines(result: dict[str, Any]) -> list[str]:
    """Write why an import refused boxes or shapes: each reason with its count and a few file names.

    Args:
        result: the result of an ``import_images`` job.

    Returns:
        One indented line per reason (``  2 boxes outside the image (a.jpg, b.jpg)``), the most frequent
        first; nothing when none was refused.
    """
    labels = result.get("labels") or {}
    words = texts("en")
    prefix = "ui.shapeimport" if labels.get("shapes") else "ui.boximport"
    lines = []
    for reason, count in sorted((labels.get("refused") or {}).items(), key=lambda pair: -pair[1]):
        number = "one" if count == 1 else "other"
        text = words.get(f"{prefix}.reason.{reason}.{number}", "{count} " + reason).replace(
            "{count}", str(count)
        )
        images = list(
            dict.fromkeys(str(i["image"]) for i in labels.get("refused_items") or [] if i["reason"] == reason)
        )
        names = ", ".join([*images[:SHOWN_FILES], *(["..."] if len(images) > SHOWN_FILES else [])])
        lines.append(f"  {text} ({names})" if names else f"  {text}")
    return lines


def refused_file_lines(result: dict[str, Any]) -> list[str]:
    """Write why an import refused files: each reason with a few file names and how many more there are.

    Args:
        result: the result of an ``import_images`` job.

    Returns:
        One indented line per reason (``  The file is empty (0 bytes): a.jpg, b.jpg and 2 more``), the most
        frequent first; nothing when no file was refused.
    """
    by_reason: dict[tuple[str, str], list[str]] = {}
    for item in result.get("refused") or []:
        text = message(str(item["code"]), item.get("params") or {}, "en").rstrip(".")
        by_reason.setdefault((str(item["code"]), text), []).append(str(item["name"]))
    left = int(result.get("refused_omitted") or 0)
    lines = []
    for (_, text), names in sorted(by_reason.items(), key=lambda pair: -len(pair[1])):
        more = len(names) - SHOWN_FILES + (left if len(by_reason) == 1 else 0)
        tail = f" and {more} more" if more > 0 else ""
        lines.append(f"  {text}: {', '.join(names[:SHOWN_FILES])}{tail}")
    if left and len(by_reason) > 1:
        lines.append(f"  and {left} more refused")
    return lines


def unreadable_line(result: dict[str, Any]) -> list[str]:
    """Name a few of the folders an import could not read, and why that happens.

    Args:
        result: the result of an ``import_images`` job.

    Returns:
        One indented line (``  not read (no permission or path too long): a/b, c, ...``); nothing when every
        folder was read.
    """
    folders = [str(name) for name in result.get("unreadable") or []]
    if not folders:
        return []
    more = len(folders) > SHOWN_FILES or bool(result.get("unreadable_omitted"))
    names = ", ".join([*folders[:SHOWN_FILES], *(["..."] if more else [])])
    return [f"  not read (no permission or path too long): {names}"]


def data_folder_line(result: dict[str, Any]) -> list[str]:
    """Say that an import left out the data folders of the app it found inside the folder.

    Args:
        result: the result of an ``import_images`` job.

    Returns:
        One indented line (``  left out the data folder of the app: cl-data``); nothing when there was none.
    """
    folders = [str(name) for name in result.get("data_folders") or []]
    return [f"  left out the data folder of the app: {', '.join(folders)}"] if folders else []


def imported_nothing(job: dict[str, Any]) -> bool:
    """Tell whether an import ended without a single image, file or label to report.

    Args:
        job: a job as ``GET /api/jobs/{id}`` gives it.

    Returns:
        True for an ``import_images`` job that is done and whose counts are all zero, whatever other files
        (not images) it ignored.
    """
    if job.get("kind") != "import_images" or job.get("state") != "done":
        return False
    counts = import_counts(job.get("result") or {})
    return [part for part in counts if not part.endswith(" ignored")] == ["0 added"]


def export_counts(result: dict[str, Any]) -> list[str]:
    """Write what an export wrote, as the report of the app says it.

    Args:
        result: the result of an ``export_dataset`` job.

    Returns:
        The images (always), then the boxes, shapes and masks when there are some, and the folder.
    """
    counts = result.get("counts") or {}
    parts = [f"{counts.get('images', 0)} images"]
    parts += counted([(counts.get(key, 0), key) for key in ("boxes", "shapes", "masks")])
    return [*parts[:-1], f"{parts[-1]} written to {result['folder']}"] if result.get("folder") else parts


def predict_counts(result: dict[str, Any]) -> list[str]:
    """Write what a prediction did, as the report of the app says it.

    Args:
        result: the result of an ``ml_predict`` job.

    Returns:
        How many images got a suggestion, or that no image was new.
    """
    predicted = result.get("predicted") or 0
    if not predicted:
        return ["no new image to suggest"]
    return [f"{predicted} {'image' if predicted == 1 else 'images'} suggested"]


def model_export_counts(result: dict[str, Any]) -> list[str]:
    """Write what the export of a version to ONNX wrote, as the message of the app says it.

    Args:
        result: the result of an ``ml_export_model`` job.

    Returns:
        The files and the folder, then whether the exported file was checked against the version: it is not
        when ONNX Runtime is missing in the environment of the models (a check that fails fails the job).
    """
    files = ", ".join(str(name) for name in result.get("files") or [])
    passed = result.get("check") == "passed"
    checked = "checked: same answers as the model" if passed else "not checked: ONNX Runtime is not installed"
    return [f"{files} written to {result.get('folder')}", checked]


# The names the screens give to the headline measures.
METRIC_NAMES = {
    "macro_f1": "macro-F1",
    "micro_f1": "micro-F1",
    "map50": "mAP50",
    "miou": "mIoU",
    "auroc": "AUROC",
}

# Why an image kept to measure is left out of a measure: the key of the measure and the words of the reason.
LEFT_OUT_WHY = {
    "similar_to_example": "nearly the same as an example",
    "without_embedding": "could not be read",
}


def measured_images(measure: dict[str, Any]) -> int:
    """Count the images a measure was made on.

    Args:
        measure: the measure of a version; ``n`` is a number for classes and anomalies, and
            ``{images, instances}`` or ``{images, pixels}`` for boxes, polygons and masks.

    Returns:
        The images, 0 when the measure does not say.
    """
    n = measure.get("n")
    images = n.get("images", 0) if isinstance(n, dict) else n
    return images if isinstance(images, int) else 0


def version_counts(result: dict[str, Any]) -> list[str]:
    """Name the version a learning or a training made, with its headline measure when it has one.

    Args:
        result: the result of a ``learn_and_suggest`` or ``ml_train`` job.

    Returns:
        For example ``version m3 made, macro-F1 0.52 on 64 images kept to measure`` (micro-F1 for a
        multi-label version), with ``(left out: 1 nearly the same as an example)`` when images kept to measure
        were left out of the measure; nothing without a version.
    """
    number = result.get("model")
    if not isinstance(number, int):
        return []
    measure = result.get("measure") or {}
    multi = measure.get("multi_label") and "micro_f1" in measure  # micro-F1 heads it, as in Models > Versions
    primary = "micro_f1" if multi else measure.get("primary")
    headline = measure.get(primary) if measure.get("status") == "measured" and primary else None
    value = headline.get("value") if isinstance(headline, dict) else headline  # multi-label: a number
    if not isinstance(value, int | float):
        return [f"version m{number} made"]
    name = METRIC_NAMES.get(str(primary), str(primary))
    images = measured_images(measure)
    text = f"version m{number} made, {name} {value:.2f} on {images} images kept to measure"
    left_out = [
        f"{count} {why}"
        for key, why in LEFT_OUT_WHY.items()
        if isinstance(count := measure.get(key), int) and count > 0
    ]
    return [f"{text} (left out: {', '.join(left_out)})" if left_out else text]


def track_counts(result: dict[str, Any]) -> list[str]:
    """Say what an import of the tracks of a video set.

    Args:
        result: the result of an ``import_tracks`` job.

    Returns:
        For example ``40 boxes on 30 frames of street.mp4``, ``2 tracks`` and, when there are some, the boxes
        ignored and the frames that failed.
    """
    frames = sum((result.get("frames") or {}).values())
    name = (result.get("video") or {}).get("name", "")
    parts = [
        f"{result.get('boxes', 0)} boxes on {frames} frames of {name}",
        f"{result.get('tracks', 0)} tracks",
    ]
    if result.get("skipped"):
        parts.append(f"{result['skipped']} boxes ignored")
    if result.get("failed"):
        parts.append(f"{result['failed']} frames failed")
    return parts


RESULT_COUNTS = {
    "import_images": import_counts,
    "import_tracks": track_counts,
    "export_dataset": export_counts,
    "ml_predict": predict_counts,
    "ml_export_model": model_export_counts,
    "learn_and_suggest": version_counts,
    "ml_train": version_counts,
}


def job_text(job: object) -> str:
    """Write the end of a job for the plain output, in one line.

    Args:
        job: the job that ended.

    Returns:
        The name of the activity, its state and the id of the job, then what an import, an export, a
        prediction, a learning or a training did (``Importing images: done (job j1): 0 added, 15
        duplicates``), then the text of the error when there is one, in the language of the refusals.
    """
    assert isinstance(job, dict)
    name = kind_name(job["kind"], job.get("params"))
    line = f"{name}: {state_word(job)} (job {job['id']})"
    summary = RESULT_COUNTS.get(job["kind"])
    parts = summary(job["result"]) if summary and job["state"] == "done" and job.get("result") else []
    if parts:
        line = f"{line}: {', '.join(parts)}"
    if job["kind"] == "import_images" and job["state"] == "done":
        result = job.get("result") or {}
        line = "\n".join(
            [
                line,
                *refused_lines(result),
                *refused_file_lines(result),
                *unreadable_line(result),
                *data_folder_line(result),
            ]
        )
    if not job.get("error_code"):
        return line
    return f"{line}\n{message(job['error_code'], job.get('error_params') or {}, chosen_language())}"
