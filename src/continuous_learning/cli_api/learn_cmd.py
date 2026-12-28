"""``continuous-learning learn`` and ``measure``: a learn round and the measure of a version."""

import argparse

from continuous_learning.cli_api.jobs import job_text, wait_for_job
from continuous_learning.cli_api.runner import (
    add_device_option,
    add_no_wait_option,
    add_type_option,
    id_segment,
    positive_number,
    project_options,
    resolve_type,
    run_command,
)
from continuous_learning.cli_api.transport import Transport
from continuous_learning.core.errors_ml import EpochsNeedFinetune, FamilyNotOfType, FamilyNotTrainable
from continuous_learning.core.errors_projects import TypeChoiceNeeded
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.ml.catalog.families import TEST_PREFIX

UNUSABLE_STATUSES = ("needs_extra", "licence_gate")  # a family that cannot train as installed
FINETUNE = "finetune"  # the approach of a family that trains (``POST .../train``)
FAMILY_HELP = (
    "family id; classification: a memory family (it learns) or a fine-tuning family (it trains); anomaly: "
    "an anomaly family; detection, segmentation: a family of boxes or of shapes (GET /api/families lists "
    "them)"
)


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
            "Boxes (detection) and shapes (segmentation) train a family, by default the one that matches "
            "by example, in the variant the server picks for the device. Classification and anomaly learn "
            "with their default family unless --family names one; a fine-tuning family of classification "
            "trains."
        ),
    )
    add_type_option(learn)
    add_device_option(learn)
    learn.add_argument("--family", default=None, help=FAMILY_HELP)
    learn.add_argument(
        "--variant", default=None, help="variant of that family (default: the one it names for the device)"
    )
    learn.add_argument(
        "--epochs",
        type=positive_number,
        default=None,
        metavar="N",
        help="most passes over the images of a training (boxes, shapes, fine-tuning families; default: the"
        " family's own)",
    )
    learn.add_argument("--download", action="store_true", help="agree to download the weights when needed")
    learn.add_argument(
        "--again",
        action="store_true",
        help="learn from the examples even when no label changed since the newest version of the same family"
        " (a copy of it); a training always runs, so it needs no --again",
    )
    measure = commands.add_parser(
        "measure",
        parents=project_options(),
        help="measure a version again on the images kept to measure (detection and segmentation only)",
        description="Measure a version again, in a detection or segmentation project. No label, suggestion or"
        " current version changes.",
    )
    measure.add_argument(
        "--model", type=positive_number, required=True, metavar="N", help="the version number"
    )
    measure.add_argument(
        "--type",
        default=None,
        help="detection or segmentation (default: the one of them the project has); classification measures "
        "itself in learn",
    )
    add_device_option(measure)
    for sub in (learn, measure):
        add_no_wait_option(sub)


def families_of(transport: Transport, annotation_type: str) -> list[dict[str, object]]:
    """List the families a person can choose for a type.

    Args:
        transport: the connection to the API.
        annotation_type: the annotation type (its functionality).

    Returns:
        The families as ``GET /api/families`` gives them. The test families (``fake-*``) count only when the
        server offers them, as on the screens.
    """
    answer = transport.call("GET", f"/api/families?functionality={annotation_type}")
    listed = answer.get("families", []) if isinstance(answer, dict) else []
    tests = isinstance(answer, dict) and bool(answer.get("test_families"))
    return [item for item in listed if tests or not str(item.get("id", "")).startswith(TEST_PREFIX)]


def family_of(transport: Transport, annotation_type: str, family_id: str) -> dict[str, object]:
    """Find a family among the families of a type.

    Args:
        transport: the connection to the API.
        annotation_type: the annotation type (its functionality).
        family_id: the family asked for.

    Returns:
        The family as ``GET /api/families`` gives it.

    Raises:
        FamilyNotOfType: if the type has no family with that id; the error lists the ones it has.
    """
    families = families_of(transport, annotation_type)
    found = next((item for item in families if item.get("id") == family_id), None)
    if found is None:
        names = ", ".join(sorted(str(item.get("id")) for item in families))
        raise FamilyNotOfType(family_id, annotation_type, names)
    return dict(found)


def is_usable(family: dict[str, object]) -> bool:
    """Tell whether a family can train now: its components are installed and its licence is accepted.

    Args:
        family: a family as ``GET /api/families`` gives it.

    Returns:
        False for a family that needs an extra, is behind a licence gate or has a licence not verified.
    """
    licence = family.get("licence")
    unverified = isinstance(licence, dict) and licence.get("verified") is False
    return family.get("status") not in UNUSABLE_STATUSES and not unverified


def usable_default(transport: Transport, annotation_type: str) -> dict[str, object]:
    """Choose the family a type trains with when none is named, as the Train screen does.

    Args:
        transport: the connection to the API.
        annotation_type: the annotation type (its functionality).

    Returns:
        Nothing to send when the recommended family of the type can be used (the server takes it); else the
        ``family`` of the first one of the type that can be used and trains by itself (not one derived from
        another version); nothing when none can.
    """
    families = families_of(transport, annotation_type)
    recommended = next((item for item in families if item.get("recommended_for")), None)
    if recommended is None or is_usable(recommended):
        return {}
    ready = next((item for item in families if is_usable(item) and item.get("approach") != "derived"), None)
    return {} if ready is None else {"family": ready.get("id")}


def learn_request(transport: Transport, args: argparse.Namespace) -> tuple[str, dict[str, object]]:
    """Choose the route of a learn round and the family part of its body.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        ``train`` or ``learn`` and the ``family`` and ``variant`` to send (none when the type keeps the
        default of the server; boxes and shapes name another family when the recommended one cannot be
        used). Boxes and shapes always train; a fine-tuning family of another type trains too.

    Raises:
        FamilyNotOfType: if ``--family`` is not a family of the type.
    """
    if args.family is None:
        chosen = {} if args.variant is None else {"variant": args.variant}
        if args.type not in OBJECT_TYPES:
            return "learn", chosen
        return "train", {**usable_default(transport, args.type), **chosen}
    found = family_of(transport, args.type, args.family)
    trains = args.type in OBJECT_TYPES or found.get("approach") == FINETUNE
    body: dict[str, object] = {"family": args.family}
    if args.variant is not None:
        body["variant"] = args.variant
    return ("train" if trains else "learn"), body


def start_learn(transport: Transport, args: argparse.Namespace) -> object:
    """Queue a learn round and follow its jobs: a training, else embedding and learning.

    Boxes, shapes and a fine-tuning family of classification train; the rest learn from the examples.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.

    Raises:
        FamilyNotTrainable: if ``--epochs`` is given and the family named learns from the examples.
        EpochsNeedFinetune: if ``--epochs`` is given with no family and the default family of the type learns
            from the examples.
    """
    resolve_type(transport, args)
    body: dict[str, object] = {"consent": args.download}
    if args.device:
        body["device"] = args.device
    route, family = learn_request(transport, args)
    body.update(family)
    if args.epochs is not None:
        if route != "train":
            raise FamilyNotTrainable(args.family) if args.family else EpochsNeedFinetune()
        body["params"] = {"epochs": args.epochs}
    if args.again and route == "learn":
        body["again"] = True
    job = transport.call(
        "POST", f"/api/projects/{id_segment(args.project)}/types/{id_segment(args.type)}/{route}", body
    )
    return job if args.no_wait else wait_for_job(transport, job)


def measure_type(transport: Transport, project_id: str) -> str:
    """Choose the annotation type ``measure`` works on when ``--type`` was not given.

    Args:
        transport: the connection to the API.
        project_id: the project.

    Returns:
        The one type of boxes or shapes of the project; with none, its first type (the API then says that
        measuring does not apply to it, naming it).

    Raises:
        TypeChoiceNeeded: if the project has several types of boxes or shapes.
    """
    project = transport.call("GET", f"/api/projects/{id_segment(project_id)}")
    types = [str(item) for item in project.get("types", [])] if isinstance(project, dict) else []
    measured = [item for item in types if item in OBJECT_TYPES]
    if len(measured) > 1:
        raise TypeChoiceNeeded(", ".join(measured))
    return measured[0] if measured else types[0]


def start_measure(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the measure of a version and follow the job.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job when it ended, or as queued with ``--no-wait``.
    """
    body: dict[str, object] = {"device": args.device} if args.device else {}
    kind = args.type or measure_type(transport, args.project)
    base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(kind)}"
    path = f"{base}/models/{args.model}/measure"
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
