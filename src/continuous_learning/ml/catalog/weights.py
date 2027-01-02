"""Weights of the components: downloaded once, only with consent, verified, cached under the workspace.

A weights file is downloaded only when it is in a component's catalogue (``ml/catalog/components.py``:
repository, pinned revision, SHA-256, size) **and** the person agreed (``consent``). Without consent a job
is refused before it is queued with ``weights_consent_required``, whose params carry the size and the
licence so the interface can ask. The download is streamed to ``<file>.part`` next to the target, hashed on
the way, and moved into place only when the size and the SHA-256 match; otherwise it is deleted
(``weights_checksum_mismatch``). A cached file is hashed again before a job uses it once it changed on disk
(``weights_check.py``); a file that no longer matches is deleted and downloaded again. A cancel stops between
two chunks and deletes the partial file.

**Guard.** The download (``core/download.py``) stops before writing a byte past the expected size (a wrong
or endless body fails as a size mismatch, with nothing larger than expected on disk). A redirect is followed
only to an ``https`` address on an allowed host (``ALLOWED_DOMAINS``: the hub and its CDN, and the hosts of
``components.DIRECT_HOSTS`` and of the examples with the storage they redirect to), or within the origin of
the first address (a local server in tests); any other redirect fails the download.

**Code.** A component with a ``code`` block (``ml/catalog/code.py``: DEIMv2) also needs its model code,
which is not shipped with the application. The same consent covers it: the refusal adds its size, names its
licence and says when the licence allows non-commercial use only (``non_commercial``, with ``licence_url``),
and the code is downloaded file by file with the weights, each file checked against its pinned size and
SHA-256.

Cache: ``<workspace>/cache/weights/<component>-<variant>-<sha256[:8]><suffix>`` (one short flat name: Windows
limits path lengths). Nothing is fixed: the workspace is ``CONTINUOUS_LEARNING_HOME``. Whether a file is
there is read from the sizes of the files of its folder, kept while the folder is unchanged (a file added,
removed or moved into place changes the modification time of the folder), so the list of the families asks
the disk for one stamp instead of one per variant.
"""

import os
import stat
import time
import urllib.error
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.download import DownloadCancelled, stream_download
from continuous_learning.core.errors_install import WeightsChecksumMismatch, WeightsDownloadFailed
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.job_entry import Cancelled, Progress
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import replace_file
from continuous_learning.ml.catalog.code import code_folder, code_ready
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.weights_check import is_intact, record

WEIGHTS_FOLDER = Path("cache") / "weights"
HUB = "https://huggingface.co"
PART = ".part"
SETTLED_NS = 2_000_000_000  # a folder changed more recently than this is listed again (one clock tick)
SIZES: StampCache[str, Mapping[str, int]] = StampCache()  # the size of each file of a folder, while unchanged


def weights_path(workspace_root: Path, component: Component, variant: Variant) -> Path | None:
    """Give where the weights of a variant are cached.

    Args:
        workspace_root: the workspace.
        component: the component.
        variant: the variant.

    Returns:
        ``<workspace>/cache/weights/<component>-<variant>-<sha[:8]><suffix>``, or None when the variant has no
        weights.
    """
    weights = variant.weights
    if weights is None:
        return None
    suffix = Path(weights.file).suffix
    return workspace_root / WEIGHTS_FOLDER / f"{component.id}-{variant.id}-{weights.sha256[:8]}{suffix}"


def is_cached(workspace_root: Path, component: Component, variant: Variant) -> bool:
    """Tell whether the weights of a variant are ready (no download needed).

    Args:
        workspace_root: the workspace.
        component: the component.
        variant: the variant.

    Returns:
        True for a variant without weights, or when the file is there with the pinned size (the SHA-256 is
        checked when it is downloaded and again by ``ensure_weights`` when the file changed).
    """
    path = weights_path(workspace_root, component, variant)
    if path is None or variant.weights is None:
        return True
    return folder_sizes(path.parent).get(path.name) == variant.weights.bytes


def folder_sizes(folder: Path) -> Mapping[str, int]:
    """Give the size of each file of a folder, from memory while the folder is unchanged.

    A listing is kept only once its folder has not changed for ``SETTLED_NS``: a file added or removed within
    the same tick of the file system clock would leave the stamp of the folder as it was. Each size is read
    from the file itself, as the sizes a listing gives can lag on Windows.

    Args:
        folder: the folder.

    Returns:
        The size of each of its files (not of its folders), by name; empty when it cannot be read.
    """
    key = os.fspath(folder)
    try:
        stamp = file_stamp(os.stat(key))
    except OSError:
        return {}
    kept = SIZES.get(key, stamp)
    if kept is not None:
        return kept
    token = SIZES.token()
    sizes: dict[str, int] = {}
    try:
        with os.scandir(key) as entries:
            names = [entry.name for entry in entries]
    except OSError:
        return {}
    for name in names:
        try:
            info = os.stat(os.path.join(key, name))
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            sizes[name] = info.st_size
    if time.time_ns() - stamp[0] > SETTLED_NS:
        SIZES.put_read(key, stamp, token, sizes)
    return sizes


def code_bytes(workspace_root: Path, component: Component) -> int:
    """Give the size of the code of a component that still has to be downloaded.

    Args:
        workspace_root: the workspace.
        component: the component.

    Returns:
        The size of its code when it is missing, else 0.
    """
    code = component.code
    if code is None or code_ready(workspace_root, component.id, code):
        return 0
    return code.bytes


def shifted(progress: Progress, done: int, total: int, received: int, _size: int) -> None:
    """Report the progress of one file of the code as the progress of all of it.

    Args:
        progress: called with the bytes received and the size of the code.
        done: the bytes of the files already downloaded.
        total: the size of the code.
        received: the bytes of this file received so far.
        _size: the size of this file (unused).
    """
    progress(done + received, total)


def model_name(component: Component, variant: Variant, language: str = "en") -> str:
    """Name a model as the person knows it: the component and its size, the name once.

    Args:
        component: the component (``SigLIP 2``).
        variant: its variant, whose label is the size (``ViT-B/16``) or already holds the name
            (``BioCLIP ViT-B/16``).
        language: the language of the component name (the English one when it has none in this language).

    Returns:
        For example ``SigLIP 2 ViT-B/16``, or ``BioCLIP ViT-B/16``.
    """
    name = component.name.get(language) or component.name.get("en", component.id)
    stem = name.split()[0]
    return variant.label if stem.casefold() in variant.label.casefold() else f"{name} {variant.label}"


def consent_error(
    workspace_root: Path,
    parts: Sequence[tuple[Component, Variant]],
    missing: Sequence[tuple[Component, Variant]],
    terms_url: str = "",
) -> WeightsConsentRequired | None:
    """Describe what a job would download: the weights that are missing and the code of its components.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        missing: the pairs whose weights are missing.
        terms_url: the licence page of a research-only family, to accept before the download even when no
            component carries non-commercial code (empty for any other family).

    Returns:
        The refusal to raise without consent, or None when nothing has to be downloaded.
    """
    coded = [component for component, _ in parts if code_bytes(workspace_root, component)]
    named = list(dict.fromkeys([*(component.id for component, _ in missing), *(item.id for item in coded)]))
    if not named:
        return None
    # name only what is fetched: the missing files, and the first part of a component that only brings code
    shown = [pair for pair in parts if pair in missing]
    shown += [
        next(pair for pair in parts if pair[0].id == item.id)
        for item in coded
        if item.id not in {c.id for c, _ in shown}
    ]
    variants = dict.fromkeys(variant.id for _, variant in shown)
    licences = [variant.weights.licence for _, variant in missing if variant.weights]
    licences += [component.code.licence for component in coded if component.code]
    terms = next((item.code for item in coded if item.code and item.code.non_commercial), None)
    size = sum(variant.weights.bytes for _, variant in missing if variant.weights)
    return WeightsConsentRequired(
        " + ".join(named),
        " + ".join(variants),
        size + sum(code_bytes(workspace_root, component) for component in coded),
        ", ".join(dict.fromkeys(licences)),
        terms.licence_url() if terms else terms_url,
        " + ".join(dict.fromkeys(model_name(component, variant) for component, variant in shown)),
    )


def require_consent(workspace_root: Path, component: Component, variant: Variant, consent: bool) -> None:
    """Refuse a job that would download weights or code the person did not agree to.

    Args:
        workspace_root: the workspace.
        component: the component.
        variant: the variant.
        consent: whether the person agreed to the download.

    Raises:
        WeightsConsentRequired: if a download is needed and ``consent`` is false.
    """
    require_consent_all(workspace_root, [(component, variant)], consent)


def ensure_weights(
    workspace_root: Path,
    component: Component,
    variant: Variant,
    consent: bool,
    progress: Progress,
    cancelled: Cancelled,
    hub: str = HUB,
) -> Path | None:
    """Make the weights of a variant and the code of its component available, downloading them when allowed.

    Args:
        workspace_root: the workspace.
        component: the component.
        variant: the variant.
        consent: whether the person agreed to the download.
        progress: called with the bytes received and the size.
        cancelled: tells whether the job was cancelled.
        hub: the address of the hub (tests give a local server).

    Returns:
        The cached file, or None when the variant has no weights.

    Raises:
        WeightsConsentRequired: if a download is needed without consent.
        DiskSpaceLow: if the file would not fit on the drive with a margin left.
        WeightsDownloadFailed: if the network or the disk failed.
        WeightsChecksumMismatch: if the file is not the pinned one.
        DownloadCancelled: if the job was cancelled during the download.
    """
    require_consent(workspace_root, component, variant, consent)
    ensure_code(workspace_root, component, consent, progress, cancelled)
    path = weights_path(workspace_root, component, variant)
    weights = variant.weights
    if path is None or weights is None:
        return None
    if is_cached(workspace_root, component, variant):
        if is_intact(workspace_root, path, weights.sha256):
            return path
        path.unlink(missing_ok=True)  # damaged on disk: downloaded again, as the person agreed before
    require_free_space(path.parent, weights.bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + PART)
    try:
        received, sha256 = stream_download(weights.url(hub), part, weights.bytes, progress, cancelled)
    except DownloadCancelled:
        part.unlink(missing_ok=True)
        raise
    except (OSError, urllib.error.URLError) as error:
        part.unlink(missing_ok=True)
        raise WeightsDownloadFailed(
            model_name(component, variant), str(getattr(error, "reason", error))
        ) from error
    if received != weights.bytes or sha256 != weights.sha256:
        part.unlink(missing_ok=True)
        found = sha256 if received == weights.bytes else f"{received} bytes"
        expected = weights.sha256 if received == weights.bytes else f"{weights.bytes} bytes"
        raise WeightsChecksumMismatch(component.id, expected, found)
    replace_file(part, path)
    record(workspace_root, path, weights.sha256)
    return path


def missing_weights(
    workspace_root: Path, parts: Sequence[tuple[Component, Variant]]
) -> list[tuple[Component, Variant]]:
    """List the components of a job whose weights still have to be downloaded.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.

    Returns:
        The pairs with weights that are not cached, in the given order.
    """
    return [
        (component, variant)
        for component, variant in parts
        if variant.weights is not None and not is_cached(workspace_root, component, variant)
    ]


def require_consent_all(
    workspace_root: Path, parts: Sequence[tuple[Component, Variant]], consent: bool, terms_url: str = ""
) -> None:
    """Refuse a job that would download the weights or the code of its components without consent.

    One answer covers them all: the error names the components and variants joined by `` + ``, the summed
    size of the missing files and their licences.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        consent: whether the person agreed to the downloads.
        terms_url: the licence page of a research-only family (see ``consent_error``); empty by default.

    Raises:
        DiskSpaceLow: if the files to download would not fit on the drive with a margin left.
        WeightsConsentRequired: if a download is needed and ``consent`` is false.
    """
    missing = missing_weights(workspace_root, parts)
    needed = sum(variant.weights.bytes for _, variant in missing if variant.weights is not None)
    if needed:
        require_free_space(workspace_root, needed)
    if consent:
        return
    refusal = consent_error(workspace_root, parts, missing, terms_url)
    if refusal is not None:
        raise refusal


def require_code_consent(
    workspace_root: Path, parts: Sequence[tuple[Component, Variant]], consent: bool
) -> None:
    """Refuse a job that runs a version with its own weights but would download the code without consent.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        consent: whether the person agreed to the download.

    Raises:
        WeightsConsentRequired: if the code of a component is missing and ``consent`` is false.
    """
    if consent:
        return
    refusal = consent_error(workspace_root, parts, [])
    if refusal is not None:
        raise refusal


def ensure_code(
    workspace_root: Path, component: Component, consent: bool, progress: Progress, cancelled: Cancelled
) -> Path | None:
    """Make the code of a component available, downloading the missing files when allowed.

    Args:
        workspace_root: the workspace.
        component: the component.
        consent: whether the person agreed to the download.
        progress: called with the bytes received and the size of the code.
        cancelled: tells whether the job was cancelled.

    Returns:
        The folder of the code, or None for a component without code.

    Raises:
        WeightsConsentRequired: if a download is needed without consent.
        WeightsDownloadFailed: if the network or the disk failed.
        WeightsChecksumMismatch: if a file is not the pinned one.
        DownloadCancelled: if the job was cancelled during the download.
    """
    code = component.code
    if code is None:
        return None
    folder = code_folder(workspace_root, component.id, code)
    if code_ready(workspace_root, component.id, code):
        return folder
    if not consent:
        raise WeightsConsentRequired(
            component.id, "", code.bytes, code.licence, code.licence_url() if code.non_commercial else ""
        )
    done = 0
    for item in code.files:
        path = folder / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + PART)
        try:
            received, sha256 = stream_download(
                code.url(item), part, item.bytes, partial(shifted, progress, done, code.bytes), cancelled
            )
        except DownloadCancelled:
            part.unlink(missing_ok=True)
            raise
        except (OSError, urllib.error.URLError) as error:
            part.unlink(missing_ok=True)
            raise WeightsDownloadFailed(
                component.name.get("en", component.id), str(getattr(error, "reason", error))
            ) from error
        if received != item.bytes or sha256 != item.sha256:
            part.unlink(missing_ok=True)
            found = sha256 if received == item.bytes else f"{received} bytes"
            raise WeightsChecksumMismatch(component.id, item.sha256, found)
        replace_file(part, path)
        done += item.bytes
    return folder
