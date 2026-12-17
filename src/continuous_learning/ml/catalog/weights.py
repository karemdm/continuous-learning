"""Weights of the components: downloaded once, only with consent, verified, cached under the workspace.

A weights file is downloaded only when it is in a component's catalogue (``ml/catalog/components.py``:
repository, pinned revision, SHA-256, size) **and** the person agreed (``consent``). Without consent a job
is refused before it is queued with ``weights_consent_required``, whose params carry the size and the
licence so the interface can ask. The download is streamed to ``<file>.part`` next to the target, hashed on
the way, and moved into place only when the size and the SHA-256 match; otherwise it is deleted
(``weights_checksum_mismatch``). A cached file is hashed again before a job uses it once it changed on disk
(``weights_check.py``); a file that no longer matches is deleted and downloaded again. A cancel stops between
two chunks and deletes the partial file.

**Guard.** The download stops before writing a byte past the expected size (a wrong or endless body fails
as a size mismatch, with nothing larger than expected on disk). A redirect is followed only to an ``https``
address on an allowed host (``ALLOWED_DOMAINS``: the hub and its CDN, and the hosts of
``components.DIRECT_HOSTS`` and of the examples with the storage they redirect to), or within the origin of
the first address (a local server in tests); any other redirect fails the download.

**Code.** A component with a ``code`` block (``ml/catalog/code.py``: DEIMv2) also needs its model code,
which is not shipped with the application. The same consent covers it: the refusal adds its size, names its
licence and says when the licence allows non-commercial use only (``non_commercial``, with ``licence_url``),
and the code is downloaded file by file with the weights, each file checked against its pinned size and
SHA-256.

Cache: ``<workspace>/cache/weights/<component>-<variant>-<sha256[:8]><suffix>`` (one short flat name: Windows
limits path lengths). Nothing is fixed: the workspace is ``CONTINUOUS_LEARNING_HOME``.
"""

import hashlib
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from functools import partial
from http.client import HTTPMessage
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_install import WeightsChecksumMismatch, WeightsDownloadFailed
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.storage import replace_file
from continuous_learning.ml.catalog.code import code_folder, code_ready
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.weights_check import is_intact, record

WEIGHTS_FOLDER = Path("cache") / "weights"
HUB = "https://huggingface.co"
CHUNK = 1024 * 1024
TIMEOUT = 60.0  # seconds without data before the download fails
PART = ".part"
USER_AGENT = "continuous-learning"
ALLOWED_DOMAINS = (  # a redirect may lead to these hosts or their subdomains, over https only
    "huggingface.co",  # the hub
    "hf.co",  # its CDN
    "github.com",  # the releases of ``DIRECT_HOSTS``
    "githubusercontent.com",  # where they redirect
    "download.pytorch.org",
    "download-r2.pytorch.org",  # where download.pytorch.org now redirects its model files
    "amazonaws.com",  # S3, and the storage the examples redirect to
    "storage.googleapis.com",
    "data.mendeley.com",
)
HTTPS = "https"

Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]


class DownloadCancelled(Exception):
    """The download stopped because the job was cancelled; the partial file was deleted."""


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
    try:
        return path.stat().st_size == variant.weights.bytes
    except OSError:
        return False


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


def consent_error(
    workspace_root: Path,
    parts: Sequence[tuple[Component, Variant]],
    missing: Sequence[tuple[Component, Variant]],
) -> WeightsConsentRequired | None:
    """Describe what a job would download: the weights that are missing and the code of its components.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        missing: the pairs whose weights are missing.

    Returns:
        The refusal to raise without consent, or None when nothing has to be downloaded.
    """
    coded = [component for component, _ in parts if code_bytes(workspace_root, component)]
    named = list(dict.fromkeys([*(component.id for component, _ in missing), *(item.id for item in coded)]))
    if not named:
        return None
    variants = dict.fromkeys(variant.id for component, variant in parts if component.id in named)
    licences = [variant.weights.licence for _, variant in missing if variant.weights]
    licences += [component.code.licence for component in coded if component.code]
    terms = next((item.code for item in coded if item.code and item.code.non_commercial), None)
    size = sum(variant.weights.bytes for _, variant in missing if variant.weights)
    return WeightsConsentRequired(
        " + ".join(named),
        " + ".join(variants),
        size + sum(code_bytes(workspace_root, component) for component in coded),
        ", ".join(dict.fromkeys(licences)),
        terms.licence_url() if terms else "",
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


def allowed_redirect(start: str, target: str) -> bool:
    """Tell whether a download may follow a redirect.

    Args:
        start: the first address of the download.
        target: the address the server redirects to.

    Returns:
        True for the origin (scheme and host) of ``start``, or an ``https`` address on an allowed host.
    """
    first, then = urlsplit(start), urlsplit(target)
    if (then.scheme, then.netloc) == (first.scheme, first.netloc):
        return True
    host = (then.hostname or "").lower()
    on_allowed = any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS)
    return then.scheme == HTTPS and on_allowed


class GuardedRedirects(urllib.request.HTTPRedirectHandler):
    """Follow only the redirects ``allowed_redirect`` accepts; any other fails the download."""

    def __init__(self, start: str) -> None:
        """Keep the first address.

        Args:
            start: the first address of the download.
        """
        super().__init__()
        self.start = start

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Refuse a redirect off the allowed hosts or away from https.

        Args:
            req: the request.
            fp: the body of the redirect.
            code: the HTTP status.
            msg: its reason.
            headers: its headers.
            newurl: the address it leads to.

        Returns:
            The request to the new address.

        Raises:
            urllib.error.HTTPError: if the redirect is not allowed.
        """
        if not allowed_redirect(self.start, newurl):
            raise urllib.error.HTTPError(
                newurl, code, f"redirect refused: {urlsplit(newurl).netloc}", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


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
        The bytes received and their SHA-256. Past ``total`` (announced or received) it stops at once, before
        writing the chunk that goes past it: the count is then above ``total`` and the caller refuses it.

    Raises:
        DownloadCancelled: if ``cancelled`` became true.
        OSError: for a network or disk failure, or a redirect that is not allowed (``urllib.error.URLError``
            is one).
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(GuardedRedirects(url))
    digest = hashlib.sha256()
    received = 0
    with opener.open(request, timeout=TIMEOUT) as response, part.open("wb") as handle:
        announced = response.length
        if announced is not None and announced > total:
            return announced, digest.hexdigest()
        while chunk := response.read(CHUNK):
            if cancelled():
                raise DownloadCancelled
            if received + len(chunk) > total:
                return received + len(chunk), digest.hexdigest()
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
        raise WeightsDownloadFailed(component.id, str(getattr(error, "reason", error))) from error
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
    workspace_root: Path, parts: Sequence[tuple[Component, Variant]], consent: bool
) -> None:
    """Refuse a job that would download the weights or the code of its components without consent.

    One answer covers them all: the error names the components and variants joined by `` + ``, the summed
    size of the missing files and their licences.

    Args:
        workspace_root: the workspace.
        parts: ``(component, variant)`` pairs the job uses together.
        consent: whether the person agreed to the downloads.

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
    refusal = consent_error(workspace_root, parts, missing)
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
            raise WeightsDownloadFailed(component.id, str(getattr(error, "reason", error))) from error
        if received != item.bytes or sha256 != item.sha256:
            part.unlink(missing_ok=True)
            found = sha256 if received == item.bytes else f"{received} bytes"
            raise WeightsChecksumMismatch(component.id, item.sha256, found)
        replace_file(part, path)
        done += item.bytes
    return folder
