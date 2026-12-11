"""Weights of the components: downloaded once, only with consent, verified, cached under the workspace.

A weights file is downloaded only when it is in a component's catalogue (``ml/catalog/components.py``:
repository, pinned revision, SHA-256, size) **and** the person agreed (``consent``). Without consent a job
is refused before it is queued with ``weights_consent_required``, whose params carry the size and the
licence so the interface can ask. The download is streamed to ``<file>.part`` next to the target, hashed on
the way, and moved into place only when the size and the SHA-256 match; otherwise it is deleted
(``weights_checksum_mismatch``). A host that answers with a web page instead of the file (a quota or a notice,
as Google Drive does) is refused before anything is written (``weights_host_refused``). A cancel stops between
two chunks and deletes the partial file.

Cache: ``<workspace>/cache/weights/<component>-<variant>-<sha256[:8]><suffix>`` (one short flat name: Windows
limits path lengths). Nothing is fixed: the workspace is ``CONTINUOUS_LEARNING_HOME``.
"""

import hashlib
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from continuous_learning.core.errors_install import (
    WeightsChecksumMismatch,
    WeightsDownloadFailed,
    WeightsHostRefused,
)
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.storage import replace_file
from continuous_learning.ml.catalog.components import Component, Variant

WEIGHTS_FOLDER = Path("cache") / "weights"
HUB = "https://huggingface.co"
CHUNK = 1024 * 1024
TIMEOUT = 60.0  # seconds without data before the download fails
PART = ".part"
USER_AGENT = "continuous-learning"

Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]


class DownloadCancelled(Exception):
    """The download stopped because the job was cancelled; the partial file was deleted."""


class HostAnsweredPage(Exception):
    """The host answered with a web page, not with the file."""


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
        True for a variant without weights, or when the file is there with the pinned size (the SHA-256 was
        checked when it was downloaded).
    """
    path = weights_path(workspace_root, component, variant)
    if path is None or variant.weights is None:
        return True
    try:
        return path.stat().st_size == variant.weights.bytes
    except OSError:
        return False


def require_consent(workspace_root: Path, component: Component, variant: Variant, consent: bool) -> None:
    """Refuse a job that would download weights the person did not agree to.

    Args:
        workspace_root: the workspace.
        component: the component.
        variant: the variant.
        consent: whether the person agreed to the download.

    Raises:
        WeightsConsentRequired: if a download is needed and ``consent`` is false.
    """
    if consent or is_cached(workspace_root, component, variant) or variant.weights is None:
        return
    raise WeightsConsentRequired(component.id, variant.id, variant.weights.bytes, variant.weights.licence)


def stream_download(
    url: str, part: Path, total: int, progress: Progress, cancelled: Cancelled
) -> tuple[int, str]:
    """Copy a download into a file, hashing it.

    Args:
        url: the address.
        part: the partial file.
        total: the size expected (for the progress).
        progress: called with the bytes received and ``total``.
        cancelled: tells whether to stop.

    Returns:
        The bytes received and their SHA-256.

    Raises:
        DownloadCancelled: if ``cancelled`` became true.
        HostAnsweredPage: if the answer is a web page (``text/html``), before anything is written.
        OSError: for a network or disk failure (``urllib.error.URLError`` is one).
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    received = 0
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        if response.headers.get_content_type() == "text/html":
            raise HostAnsweredPage
        with part.open("wb") as handle:
            while chunk := response.read(CHUNK):
                if cancelled():
                    raise DownloadCancelled
                handle.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                progress(min(received, total), total)
            handle.flush()
            os.fsync(handle.fileno())
    return received, digest.hexdigest()


def ensure_weights(
    workspace_root: Path,
    component: Component,
    variant: Variant,
    consent: bool,
    progress: Progress,
    cancelled: Cancelled,
    hub: str = HUB,
) -> Path | None:
    """Make the weights of a variant available, downloading them when allowed.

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
        WeightsDownloadFailed: if the network or the disk failed.
        WeightsChecksumMismatch: if the file is not the pinned one.
        WeightsHostRefused: if the host answered with a web page instead of the file.
        DownloadCancelled: if the job was cancelled during the download.
    """
    path = weights_path(workspace_root, component, variant)
    weights = variant.weights
    if path is None or weights is None:
        return None
    if is_cached(workspace_root, component, variant):
        return path
    require_consent(workspace_root, component, variant, consent)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + PART)
    try:
        received, sha256 = stream_download(weights.url(hub), part, weights.bytes, progress, cancelled)
    except DownloadCancelled:
        part.unlink(missing_ok=True)
        raise
    except HostAnsweredPage as error:
        part.unlink(missing_ok=True)
        host = urllib.parse.urlsplit(weights.url(hub)).hostname or ""
        raise WeightsHostRefused(component.id, host) from error
    except (OSError, urllib.error.URLError) as error:
        part.unlink(missing_ok=True)
        raise WeightsDownloadFailed(component.id, str(getattr(error, "reason", error))) from error
    if received != weights.bytes or sha256 != weights.sha256:
        part.unlink(missing_ok=True)
        found = sha256 if received == weights.bytes else f"{received} bytes"
        expected = weights.sha256 if received == weights.bytes else f"{weights.bytes} bytes"
        raise WeightsChecksumMismatch(component.id, expected, found)
    replace_file(part, path)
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
    workspace_root: Path, parts: Sequence[tuple[Component, Variant]], consent: bool
) -> None:
    """Refuse a job that would download the weights of several components without the person's consent.

    One answer covers them all: the error names the components and variants joined by `` + ``, the summed
    size of the missing files and their licences.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        consent: whether the person agreed to the downloads.

    Raises:
        WeightsConsentRequired: if a download is needed and ``consent`` is false.
    """
    missing = missing_weights(workspace_root, parts)
    if consent or not missing:
        return
    licences = list(dict.fromkeys(variant.weights.licence for _, variant in missing if variant.weights))
    raise WeightsConsentRequired(
        " + ".join(component.id for component, _ in missing),
        " + ".join(variant.id for _, variant in missing),
        sum(variant.weights.bytes for _, variant in missing if variant.weights),
        ", ".join(licences),
    )
