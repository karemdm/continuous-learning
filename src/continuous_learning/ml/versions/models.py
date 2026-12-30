"""The model cards of a project: one small immutable file per time the person taught the model.

On disk, inside the project folder::

    models/m<N>/card.json
    models/m<N>/answers.json      what the version answered for every image it saw (``versions.py``)
    models/m<N>/measure.json      the newest measure of a version of boxes, made by "Measure again"
    models/m<N>/support.json      the ids of the images it learned from (``{"format_version", "ids"}``)
    models/m<N>/check.json        the ids of the images kept to measure when it was made (the same shape),
                                  so that its data can be exported again (``ml/versions/version_set.py``)
    models/m<N>/head.npz          the head of a memory version, to export it (``heads.head_arrays``)
    models/m<N>/weights/          the fine-tuned weights (family ``cls-finetune-timm``)
    models/retired.json           {"format_version": 1, "highest": 3, "types": {"classification": 3}}: the
                                  largest number a deleted one had, overall and per annotation type

``N`` counts from 1 in the project; ``reserve_number`` takes the next one atomically (creating the folder),
so two jobs on different lanes never get the same number. Until its card is written the folder holds
``reserved.json`` (``{"format_version", "job"}``): a job that resumes after a restart takes the same number
again (no empty folder, no gap), and at start the unfinished folder of a job that will not resume goes
(``drop_unfinished``); a folder with a card is never removed there. A deleted version leaves its number
behind in ``retired.json``: the numbers are never reused, so "m2" always means the same learning.
A card is written once, after the learning finished, and never changed (``measure.json`` only replaces the
``measure`` it shows, so the card of the day it was made stays on disk): a new learning (after new labels)
makes the next card, so the history of what the model was and how well it did stays as it was. The card holds
numbers only (family, head or network, examples per class, the fingerprint of the support and of the labels,
what was measured), never the embeddings or the images.
"""

import copy
import os
import re
import shutil
from collections.abc import Collection, Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ModelFilesMissing, ModelNotFound
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, write_bytes, write_json
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.exclusions import excluded_in, exclusion_fingerprint
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.curation.roles import RoleChange, RoleChanges, role_changes
from continuous_learning.ml.measure.primary import with_primary
from continuous_learning.ml.versions.data_state import data_block

FORMAT_VERSION = 1
MODELS_FOLDER = "models"
CARD_FILE = "card.json"
SUPPORT_FILE = "support.json"
CHECK_FILE = "check.json"
NEAR_FILE = "near.json"  # the near-duplicate groups of its examples and images kept to measure, as measured
MEASURE_FILE = "measure.json"
HEAD_FILE = "head.npz"
RETIRED_FILE = "retired.json"
LIKELY_FILE = (
    "likely_level.json"  # the Likely level a person chose for the next round (``measure/likely_choice.py``)
)
# the anomaly threshold goal a person chose for the next version (``anomaly/threshold_choice.py``)
THRESHOLD_FILE = "threshold.json"
RESERVED_FILE = (
    "reserved.json"  # in the folder of a version whose card is not written yet: the job holding it
)
FOLDER_PATTERN = re.compile(r"^m(\d+)$")
# per support file: the images the project listed and how many of the support were not among them
SUPPORT_MISSING: StampCache[str, tuple[Container[str], int]] = StampCache()
# per check file: the images a version was made with that were kept to measure (None when it cannot be read)
CHECKS: StampCache[str, tuple[frozenset[str] | None]] = StampCache()
# per card file: the card as written (a card is never replaced, so Models does not read every card each call)
CARDS: StampCache[str, JsonObject] = StampCache()


def models_dir(project_dir: Path) -> Path:
    """Give the folder of the models of a project.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models``.
    """
    return project_dir / MODELS_FOLDER


def card_path(project_dir: Path, number: int) -> Path:
    """Give the file of the card of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        ``<project>/models/m<number>/card.json``.
    """
    return models_dir(project_dir) / f"m{number}" / CARD_FILE


def numbers(project_dir: Path) -> list[int]:
    """List the numbers of the models of a project.

    Args:
        project_dir: the project folder.

    Returns:
        The numbers in ascending order (empty before the first learning).
    """
    try:
        with os.scandir(models_dir(project_dir)) as items:
            found = [FOLDER_PATTERN.match(item.name) for item in items if item.is_dir()]
    except OSError:  # no models folder yet (or it cannot be listed)
        return []
    return sorted(int(match.group(1)) for match in found if match is not None)


def retired_highest(project_dir: Path) -> int:
    """Give the largest number a deleted version had.

    Args:
        project_dir: the project folder.

    Returns:
        The number, 0 when no version was ever deleted (or the file cannot be read).
    """
    path = models_dir(project_dir) / RETIRED_FILE
    if not path.is_file():
        return 0
    try:
        return int(read_json(path, FORMAT_VERSION)["highest"])
    except (AppError, KeyError, TypeError, ValueError):
        return 0


def has_version(project_dir: Path, annotation_type: str, number: int | None) -> bool:
    """Tell whether a version of an annotation type exists (its card can be read).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version, or None.

    Returns:
        True when the card exists, can be read and is of the annotation type; False for None.
    """
    if number is None or not card_path(project_dir, number).is_file():
        return False
    try:
        return read_card(project_dir, number).get("type") == annotation_type
    except AppError:
        return False


def retired_types(project_dir: Path) -> dict[str, int]:
    """Give, per annotation type, the largest number a deleted version of that type had.

    Args:
        project_dir: the project folder.

    Returns:
        Annotation type to number; empty when no version was deleted since the types were kept (or the file
        cannot be read).
    """
    path = models_dir(project_dir) / RETIRED_FILE
    if not path.is_file():
        return {}
    try:
        types = read_json(path, FORMAT_VERSION).get("types", {})
        return {str(key): int(value) for key, value in types.items()}
    except (AppError, AttributeError, TypeError, ValueError):
        return {}


def retire_number(project_dir: Path, number: int, annotation_type: str | None = None) -> None:
    """Remember that a version was deleted, so its number is never given again.

    Args:
        project_dir: the project folder.
        number: the number of the version about to be deleted.
        annotation_type: its annotation type; when given, the largest deleted number of the type is kept too
            (``versions.suggesting_version`` reads it).
    """
    types = retired_types(project_dir)
    if annotation_type is not None:
        types[annotation_type] = max(number, types.get(annotation_type, 0))
    highest = max(number, retired_highest(project_dir))
    data: JsonObject = {"format_version": FORMAT_VERSION, "highest": highest}
    if types:
        data["types"] = types
    write_json(models_dir(project_dir) / RETIRED_FILE, data)


def next_number(project_dir: Path) -> int:
    """Give the number the next model gets.

    Args:
        project_dir: the project folder.

    Returns:
        One more than the largest number a version has or had, 1 for the first.
    """
    found = numbers(project_dir)
    return max(found[-1] if found else 0, retired_highest(project_dir)) + 1


def reserve_number(project_dir: Path, job_id: str | None = None) -> int:
    """Take the number of the next model by creating its folder (safe when two jobs end at once).

    A job that resumes after a restart gets the number it had reserved, its folder emptied of what the first
    attempt wrote before the card.

    Args:
        project_dir: the project folder.
        job_id: the job that makes the version; its folder then holds ``reserved.json`` until the card.

    Returns:
        The number; its folder ``models/m<N>`` exists and has no card yet.
    """
    models_dir(project_dir).mkdir(parents=True, exist_ok=True)
    held = None if job_id is None else reserved_by(project_dir, job_id)
    if held is not None:
        folder = version_dir(project_dir, held)
        for item in folder.iterdir():
            if item.name != RESERVED_FILE:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        return held
    number = next_number(project_dir)
    while True:
        try:
            (models_dir(project_dir) / f"m{number}").mkdir()
        except FileExistsError:
            number += 1
            continue
        if job_id is not None:
            write_json(
                version_dir(project_dir, number) / RESERVED_FILE,
                {"format_version": FORMAT_VERSION, "job": job_id},
            )
        return number


def holder(project_dir: Path, number: int) -> str | None:
    """Give the job that reserved a version whose card is not written yet.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The job id, or None when the version has a card, no ``reserved.json`` or one that cannot be read.
    """
    path = version_dir(project_dir, number) / RESERVED_FILE
    if card_path(project_dir, number).exists() or not path.is_file():
        return None
    try:
        job = read_json(path, FORMAT_VERSION).get("job")
    except AppError:
        return None
    return job if isinstance(job, str) else None


def reserved_by(project_dir: Path, job_id: str) -> int | None:
    """Find the number a job reserved and has not finished yet.

    Args:
        project_dir: the project folder.
        job_id: the job.

    Returns:
        The number, or None when the job holds none.
    """
    return next((number for number in numbers(project_dir) if holder(project_dir, number) == job_id), None)


def drop_unfinished(project_dir: Path, keep: Collection[str]) -> list[int]:
    """Remove the folders of versions that were never finished, unless a job that resumes holds them.

    Run at start, before any job: a folder without a card goes when the job that reserved it is not in
    ``keep``, or when it is empty (a reservation made before ``reserved.json`` existed). A folder with files
    and no record of its job is kept, and a folder with a card is never touched.

    Args:
        project_dir: the project folder.
        keep: the jobs that go back to the queue.

    Returns:
        The numbers whose folder was removed.
    """
    dropped: list[int] = []
    for number in numbers(project_dir):
        folder = version_dir(project_dir, number)
        if card_path(project_dir, number).exists():
            continue
        job = holder(project_dir, number)
        if (job is not None and job not in keep) or (job is None and not any(folder.iterdir())):
            shutil.rmtree(folder, ignore_errors=True)
            dropped.append(number)
    return dropped


def version_dir(project_dir: Path, number: int) -> Path:
    """Give the folder of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        ``<project>/models/m<number>``.
    """
    return models_dir(project_dir) / f"m{number}"


def model_files(card: JsonObject) -> tuple[str, ...]:
    """Name the files of a version that are its model, as its card lists them.

    Args:
        card: the card of the version.

    Returns:
        The paths relative to the version folder (``artefact.files``, or ``artefact.file``); empty when the
        card lists none.
    """
    artefact = card.get("artefact")
    if not isinstance(artefact, dict):
        return ()
    files = artefact.get("files")
    if isinstance(files, list):
        return tuple(str(name) for name in files)
    single = artefact.get("file")
    return (str(single),) if single else ()


def lacks_model_files(project_dir: Path, card: JsonObject) -> bool:
    """Tell whether a version misses a file of its model (an archive imported without them).

    Args:
        project_dir: the project folder.
        card: the card of the version.

    Returns:
        True when a file its card lists is not in its folder.
    """
    folder = version_dir(project_dir, int(card["number"]))
    return any(not (folder / name).is_file() for name in model_files(card))


def require_model_files(project_dir: Path, card: JsonObject) -> None:
    """Refuse a version that misses a file of its model before a job tries to load it.

    Args:
        project_dir: the project folder.
        card: the card of the version.

    Raises:
        ModelFilesMissing: if a file its card lists is not in its folder.
    """
    if lacks_model_files(project_dir, card):
        raise ModelFilesMissing(int(card["number"]))


def write_head(project_dir: Path, number: int, arrays: dict[str, np.ndarray]) -> Path:
    """Keep the head of a memory version next to its card (written before the card, never replaced).

    Args:
        project_dir: the project folder.
        number: the model number (its folder was reserved).
        arrays: what ``heads.head_arrays`` gives.

    Returns:
        The file, ``<project>/models/m<number>/head.npz``.
    """
    path = version_dir(project_dir, number) / HEAD_FILE
    write_bytes(path, lambda handle: np.savez(handle, allow_pickle=False, **arrays))
    return path


def write_card(
    project_dir: Path,
    number: int,
    card: JsonObject,
    support_ids: Sequence[str] | None = None,
    check: Sequence[str] | None = None,
    entries: Mapping[str, LabelEntry | None] | None = None,
) -> None:
    """Write the card of a model, and the ids of the images it learned from. A card is never replaced.

    Args:
        project_dir: the project folder.
        number: the model number (its folder may have been reserved already).
        card: the card (``number`` and ``format_version`` are filled in).
        support_ids: the ids of the images the model learned from, kept next to the card so that it can say
            later how many of them no longer exist; None writes no list.
        check: the ids of the images kept to measure when the model was made (``check_ids``), kept so that
            its data can be exported again; None writes no list.
        entries: the label index entries the learning read, kept as the ``data`` fingerprint so that Models
            can say later when the labels changed (``data_state.py``); None keeps none.

    Raises:
        FileExistsError: if the model already has a card.
    """
    path = card_path(project_dir, number)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    excluded = excluded_in(project_dir)
    kept: JsonObject = (
        {"exclusions": {"n": len(excluded), "fingerprint": exclusion_fingerprint(excluded)}}
        if excluded
        else {}
    )
    if entries is not None:
        kept["data"] = data_block(entries, excluded)
    write_json(path, {"format_version": FORMAT_VERSION, "number": number, **kept, **card})
    CARDS.drop(str(path))
    if support_ids is not None:
        support = path.with_name(SUPPORT_FILE)
        write_json(support, {"format_version": FORMAT_VERSION, "ids": sorted(support_ids)})
        SUPPORT_MISSING.drop(str(support))
    if check is not None:
        write_json(path.with_name(CHECK_FILE), {"format_version": FORMAT_VERSION, "ids": sorted(check)})
        write_near(path.with_name(NEAR_FILE), project_dir, [*check, *(support_ids or [])])
    path.with_name(RESERVED_FILE).unlink(missing_ok=True)  # the version is finished


def write_near(path: Path, project_dir: Path, ids: Sequence[str]) -> None:
    """Keep the near-duplicate groups a version was measured with, so a later embedding does not change them.

    Args:
        path: the file (``near.json`` next to the card).
        project_dir: the project folder (its groups now are the ones the learning just used).
        ids: the images kept to measure and the examples of the version.
    """
    found = load_groups(project_dir)
    by_image = {} if found is None else found.by_image
    kept = {image_id: by_image[image_id] for image_id in sorted(set(ids)) if image_id in by_image}
    write_json(path, {"format_version": FORMAT_VERSION, "groups": kept})


def read_support(project_dir: Path, number: int) -> list[str] | None:
    """Read the ids of the images a model learned from.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The ids, or None when the model has no list (made before it was kept) or the file cannot be read.
    """
    return read_ids(version_dir(project_dir, number) / SUPPORT_FILE)


def support_missing(project_dir: Path, number: int, known: Container[str]) -> int | None:
    """Count the images a model learned from that the project no longer lists.

    The count is kept while ``support.json`` and ``known`` (the mapping the image store gives, the same object
    until the images change) stay the same, so Models does not read every list on each call.

    Args:
        project_dir: the project folder.
        number: the model number.
        known: the images the project lists now.

    Returns:
        The count, or None when the model has no list (made before it was kept) or the file cannot be read.
    """
    path = version_dir(project_dir, number) / SUPPORT_FILE
    try:
        stamp = file_stamp(path.stat())
    except OSError:
        return None
    key = str(path)
    kept = SUPPORT_MISSING.get(key, stamp)
    if kept is not None and kept[0] is known:
        return kept[1]
    token = SUPPORT_MISSING.token()
    ids = read_ids(path)
    if ids is None:
        return None
    gone = sum(1 for image_id in ids if image_id not in known)
    SUPPORT_MISSING.put_read(key, stamp, token, (known, gone))
    return gone


def read_check(project_dir: Path, number: int) -> list[str] | None:
    """Read the ids of the images that were kept to measure when a model was made.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The ids, or None when the model has no list (made before it was kept) or the file cannot be read.
    """
    return read_ids(version_dir(project_dir, number) / CHECK_FILE)


def check_ids(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """Give the images kept to measure among the entries a learning read.

    Args:
        entries: image id to its label index entry (None for an image without one).

    Returns:
        The ids of the images kept to measure, sorted.
    """
    return sorted(key for key, entry in entries.items() if entry is not None and entry.in_evaluation)


def read_ids(path: Path) -> list[str] | None:
    """Read a list of image ids kept next to a card.

    Args:
        path: the file (``support.json`` or ``check.json``).

    Returns:
        The ids, or None when there is no file or it cannot be read.
    """
    if not path.is_file():
        return None
    try:
        return [str(item) for item in read_json(path, FORMAT_VERSION)["ids"]]
    except (AppError, KeyError, TypeError):
        return None


def files_in(folder: Path) -> dict[str, os.DirEntry[str]]:
    """List the files of a folder in one listing (in place of a ``stat`` per name).

    Args:
        folder: the folder.

    Returns:
        Name to entry; empty when the folder is missing or cannot be listed.
    """
    try:
        with os.scandir(folder) as items:
            return {item.name: item for item in items if item.is_file()}
    except OSError:
        return {}


def stored_card(path: Path, entry: os.DirEntry[str]) -> JsonObject:
    """Read a card as written, kept while the file keeps its stamp.

    Args:
        path: the card file.
        entry: its entry in the listing of the version folder.

    Returns:
        A copy of the card, so a caller that changes it does not change the one kept.

    Raises:
        DamagedFile: if the file is gone, cannot be read or is not a card.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    try:
        stamp = file_stamp(entry.stat())
    except OSError as error:
        raise DamagedFile(path) from error
    key = str(path)
    kept = CARDS.get(key, stamp)
    if kept is None:
        token = CARDS.token()
        kept = read_json(path, FORMAT_VERSION)
        CARDS.put_read(key, stamp, token, kept)
    return copy.deepcopy(kept)


@dataclass(frozen=True)
class MeasureBasis:
    """What tells whether a measure still grades the images kept to measure, read once for many cards.

    Attributes:
        exclusions: the fingerprint of the excluded images now.
        excluded: the excluded images now.
        roles: the last role change of each annotation type.
    """

    exclusions: str
    excluded: frozenset[str]
    roles: RoleChanges


def measure_basis(project_dir: Path) -> MeasureBasis:
    """Read what tells whether a measure still grades the images kept to measure, once for many cards.

    Args:
        project_dir: the project folder.

    Returns:
        The excluded images now (and their fingerprint) and the last role change of each annotation type.
    """
    excluded = excluded_in(project_dir)
    return MeasureBasis(exclusion_fingerprint(excluded), excluded, role_changes(project_dir))


def read_card(project_dir: Path, number: int) -> JsonObject:
    """Read the card of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The card, with the newest measure and, when a person chose them, ``likely_choice`` (the Likely level
        kept for the next round) and ``threshold_choice`` (the anomaly threshold goal kept for the next
        version).

    Raises:
        DamagedFile: if the file is missing, cannot be read or has no ``number``.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    present = files_in(version_dir(project_dir, number))
    return card_from(project_dir, number, present, measure_basis(project_dir))


def card_from(
    project_dir: Path,
    number: int,
    present: Mapping[str, os.DirEntry[str]],
    basis_now: MeasureBasis,
) -> JsonObject:
    """Read the card of a model from the listing of its folder (``read_card``, for a caller that reads many).

    Args:
        project_dir: the project folder.
        number: the model number.
        present: what ``files_in`` gives for the folder of the model.
        basis_now: what ``measure_basis`` gives now.

    Returns:
        What ``read_card`` returns.

    Raises:
        DamagedFile: if the file is missing, cannot be read or has no ``number``.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = card_path(project_dir, number)
    if CARD_FILE not in present:
        raise DamagedFile(path)
    card = stored_card(path, present[CARD_FILE])
    if card.get("number") != number:
        raise DamagedFile(path)
    recorded = str(card.get("exclusions", {}).get("fingerprint", ""))
    basis = str(card.get("created", ""))
    newest: JsonObject | None = None
    if MEASURE_FILE in present:
        newest = read_json(path.with_name(MEASURE_FILE), FORMAT_VERSION)
        card = {**card, "measure": newest["measure"], "measured_again": newest["measured_at"]}
        recorded, basis = str(newest.get("exclusions", "")), str(newest["measured_at"])
    for name, key in ((LIKELY_FILE, "likely_choice"), (THRESHOLD_FILE, "threshold_choice")):
        if name in present:
            card = {**card, key: read_json(path.with_name(name), FORMAT_VERSION)["choice"]}
    change = basis_now.roles.of(str(card.get("type", "")))
    measured = None
    if change is not None and change.measure is not None and basis and basis < change.changed:
        measured = measured_on(path, present, newest)
    moved = roles_moved(change, basis, measured, basis_now.excluded)
    return with_primary({**card, **not_comparable(recorded, basis_now.exclusions, moved)})


def measured_on(
    path: Path, present: Mapping[str, os.DirEntry[str]], newest: JsonObject | None
) -> frozenset[str] | None:
    """Read the images kept to measure that the newest measure of a version graded.

    Args:
        path: the card file of the version.
        present: what ``files_in`` gives for its folder.
        newest: the measure made again (``measure.json``), or None when it has only the one of its card.

    Returns:
        The ids: of the measure made again, else the ones kept to measure when the version was made; None when
        they were not kept (an older version).
    """
    if newest is not None:
        ids = newest.get("check")
        return frozenset(str(item) for item in ids) if isinstance(ids, list) else None
    if CHECK_FILE not in present:
        return None
    check = path.with_name(CHECK_FILE)
    try:
        stamp = file_stamp(present[CHECK_FILE].stat())
    except OSError:
        return None
    kept = CHECKS.get(str(check), stamp)
    if kept is not None:
        return kept[0]
    token = CHECKS.token()
    ids_read = read_ids(check)
    found = None if ids_read is None else frozenset(ids_read)
    CHECKS.put_read(str(check), stamp, token, (found,))
    return found


def roles_moved(
    change: RoleChange | None, basis: str, measured: frozenset[str] | None, excluded: frozenset[str]
) -> bool:
    """Tell whether images of the type of a version changed role in a way its measure does not count.

    Args:
        change: the last role change of the type of the version (``RoleChanges.of``), or None.
        basis: when the measure was made (ISO 8601 UTC).
        measured: the images kept to measure that the measure graded, or None when not known.
        excluded: the excluded images now (their change is the ``exclusions`` flag).

    Returns:
        True when the roles changed after the measure and the set kept to measure now differs from the one it
        graded (by the time alone when either set is not known).
    """
    if change is None or not basis or basis >= change.changed:
        return False
    if change.measure is None or measured is None:
        return True
    return bool((measured ^ change.measure) - excluded)


def not_comparable(recorded: str, excluded_now: str, roles: bool) -> JsonObject:
    """Say whether the measure of a version still grades the images the project keeps to measure.

    Args:
        recorded: the fingerprint of the excluded images when the measure was made.
        excluded_now: the fingerprint of the excluded images now.
        roles: whether images of its type changed role since in a way its measure does not count
            (``roles_moved``).

    Returns:
        ``{"measure_not_comparable": [...]}`` with ``exclusions`` (the excluded images changed since) and
        ``roles``; empty when the measure still holds.
    """
    reasons = []
    if recorded != excluded_now:
        reasons.append("exclusions")
    if roles:
        reasons.append("roles")
    return {"measure_not_comparable": reasons} if reasons else {}


def write_measure(
    project_dir: Path,
    number: int,
    measure: JsonObject,
    measured_at: str,
    check: Collection[str] | None = None,
) -> None:
    """Keep the newest measure of a version; ``read_card`` shows it in place of the one of the card.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        measure: the measure (its ``summary``).
        measured_at: when it was made (ISO 8601 UTC).
        check: the ids of the images kept to measure when it was made (``check_ids``), so a later role
            change that leaves them as they were does not flag it; None keeps none.
    """
    kept: JsonObject = {} if check is None else {"check": sorted(check)}
    write_json(
        version_dir(project_dir, number) / MEASURE_FILE,
        {
            "format_version": FORMAT_VERSION,
            "measure": measure,
            "measured_at": measured_at,
            "exclusions": exclusion_fingerprint(excluded_in(project_dir)),
            **kept,
        },
    )


def list_cards(project_dir: Path, annotation_type: str | None = None) -> list[JsonObject]:
    """Read the cards of a project, oldest first; a damaged card is left out.

    A version still being written (its folder is there, its card not yet) is left out quietly.

    Args:
        project_dir: the project folder.
        annotation_type: when given, only the models of this annotation type.

    Returns:
        The cards.
    """
    cards: list[JsonObject] = []
    basis_now = measure_basis(project_dir)
    for number in numbers(project_dir):
        present = files_in(version_dir(project_dir, number))
        if CARD_FILE not in present:  # a version still being written
            continue
        try:
            card = card_from(project_dir, number, present, basis_now)
        except DamagedFile:
            continue
        if annotation_type is None or card.get("type") == annotation_type:
            cards.append(card)
    return cards


def version_card(project_dir: Path, annotation_type: str, number: int) -> JsonObject:
    """Read the card of a version of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        The card.

    Raises:
        ModelNotFound: if the type has no such version, or its card is damaged (only a damage is logged).
    """
    if not card_path(project_dir, number).is_file():
        raise ModelNotFound(number)
    try:
        card = read_card(project_dir, number)
    except DamagedFile as error:
        raise ModelNotFound(number) from error
    if card.get("type") != annotation_type:
        raise ModelNotFound(number)
    return card
