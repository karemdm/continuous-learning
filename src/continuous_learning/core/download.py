"""Streamed downloads over https: hashed on the way, bounded by the expected size, cancellable.

A download is streamed into a partial file and hashed while it is written. It stops before writing a byte
past the expected size, so a wrong or endless body comes back as a count above the size and the caller
refuses it. A redirect is followed only to an ``https`` address on an allowed host (``ALLOWED_DOMAINS``) or
within the origin of the first address (a local server in tests); any other redirect fails the download. A
cancel stops between two chunks.
"""

import hashlib
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from http.client import HTTPMessage
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

CHUNK = 1024 * 1024
TIMEOUT = 60.0  # seconds without data before the download fails
USER_AGENT = "continuous-learning"
ALLOWED_DOMAINS = (  # a redirect may lead to these hosts or their subdomains, over https only
    "huggingface.co",  # the hub
    "hf.co",  # its CDN
    "github.com",  # the releases of the direct hosts of the components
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
    """The download stopped because the job was cancelled; the caller deletes the partial file."""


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
        total: the most bytes accepted (the size expected); also the total given to ``progress``.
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
