"""Static files served from memory: the page loads hundreds of small modules, each one a trip to the disk.

``StaticFiles`` finds, opens and streams a file on a worker thread for every request; a cold page of the
interface asks for more than two hundred of them, so the answers cost more than the files are worth. A copy
of each file read is kept in memory, with its compressed form for the text types, and served without a thread.
Every request checks the size and the time of the file, so a file that changes is read again.
"""

import gzip
import os
from dataclasses import dataclass
from typing import Final

from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.responses import FileResponse, Response
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Scope

SERVED_METHODS: Final = ("GET", "HEAD")
PACK_FROM_BYTES: Final = 1024  # a smaller file gains nothing from gzip
PACK_LEVEL: Final = 6
PACKED_TYPES: Final = ("text/", "application/javascript", "application/json", "image/svg+xml")
HTTP_OK: Final = 200


@dataclass(frozen=True)
class Copy:
    """One file kept in memory.

    Attributes:
        file: the path of the file on disk.
        stamp: its size and modification time when it was read.
        media_type: the type the response names.
        headers: the ``ETag`` and ``Last-Modified`` of the file.
        body: the bytes of the file.
        packed: the gzip form of the bytes, or None for a type or a size that is not worth it.
    """

    file: str
    stamp: tuple[int, int]
    media_type: str | None
    headers: dict[str, str]
    body: bytes
    packed: bytes | None


def pack(body: bytes, media_type: str | None) -> bytes | None:
    """Compress a file once, when its type is text and it is big enough to gain.

    Args:
        body: the bytes of the file.
        media_type: the type of the file.

    Returns:
        The gzip bytes, or None.
    """
    if len(body) < PACK_FROM_BYTES or not (media_type or "").startswith(PACKED_TYPES):
        return None
    return gzip.compress(body, PACK_LEVEL, mtime=0)


def stamp_of(file: str) -> tuple[int, int] | None:
    """Read the size and the modification time of a file.

    Args:
        file: the path.

    Returns:
        The pair, or None when the file is gone.
    """
    try:
        info = os.stat(file)
    except OSError:
        return None
    return info.st_size, info.st_mtime_ns


class CachedFiles(StaticFiles):
    """Static files that are read once and then answered from memory (see the module).

    Attributes:
        copies: the files read, by the path asked for.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.copies: dict[str, Copy] = {}

    def answer(self, copy: Copy, scope: Scope) -> Response:
        """Build the response of a copy: a 304 when the browser has it, else the gzip or the plain bytes.

        Args:
            copy: the file.
            scope: the ASGI scope of the request.

        Returns:
            The response.
        """
        request_headers = Headers(scope=scope)
        use_packed = copy.packed is not None and "gzip" in request_headers.get("accept-encoding", "")
        headers = dict(copy.headers)
        body = copy.body
        if copy.packed is not None:
            headers["vary"] = "Accept-Encoding"
        if use_packed and copy.packed is not None:
            body = copy.packed
            headers["content-encoding"] = "gzip"
            headers["etag"] = headers["etag"][:-1] + '-gz"'
        named = Headers(headers=headers)
        if self.is_not_modified(named, request_headers):
            return NotModifiedResponse(named)
        return Response(body, media_type=copy.media_type, headers=headers)

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve a file from memory when its copy is current, else read it and keep the copy.

        Args:
            path: the path of the file under the folder.
            scope: the ASGI scope of the request.

        Returns:
            The response.
        """
        if scope["method"] not in SERVED_METHODS:
            return await super().get_response(path, scope)
        copy = self.copies.get(path)
        if copy is not None and stamp_of(copy.file) == copy.stamp:
            return self.answer(copy, scope)
        response = await super().get_response(path, scope)
        if not isinstance(response, FileResponse) or response.status_code != HTTP_OK:
            return response
        stat = response.stat_result
        if stat is None:
            return response
        with open(response.path, "rb") as stream:
            body = stream.read()
        headers = {
            name: response.headers[name] for name in ("etag", "last-modified") if name in response.headers
        }
        copy = Copy(
            str(response.path),
            (stat.st_size, stat.st_mtime_ns),
            response.media_type,
            headers,
            body,
            pack(body, response.media_type),
        )
        self.copies[path] = copy
        return self.answer(copy, scope)
