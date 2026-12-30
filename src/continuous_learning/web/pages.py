"""The pages of the interface: the shell served at ``/`` and the texts of the interface.

The shell is one HTML page (``templates/base.html`` and ``index.html``) with plain CSS and ES modules under
``static/`` (no build step, no CDN). The texts of the page are written in the language of the request, and the
script reads the same texts from ``GET /api/i18n/{lang}`` to translate the page when the language changes.
The texts come from the route, not from a copy under ``static/``, so ``i18n/*.json`` stays the only source.
"""

import hashlib
import json
import mimetypes
import os
import re
from functools import cache, lru_cache
from pathlib import Path, PurePath
from typing import Literal
from urllib.parse import parse_qs

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import Response
from starlette.types import Scope

from continuous_learning import __version__
from continuous_learning.core.errors import LANGUAGES, texts
from continuous_learning.paths import WEB_DIR
from continuous_learning.web.errors import request_language
from continuous_learning.web.static_cache import CachedFiles

STATIC_DIR = WEB_DIR / "static"
VERSIONED_PREFIX = "/static/v"
CACHE_FOREVER = "public, max-age=31536000, immutable"
BUILD_DIGITS = 12
HTTP_OK = 200
MAIN_MODULE = "js/main.js"
PAGES_FOLDER = "js/pages"  # the pages of the sections, read with `import()` by main.js
# a static `import ... from "./x.js"` or `import "./x.js"` at the start of a line; `import()` of a page is
# left out
STATIC_IMPORT = re.compile(
    r'^\s*(?:import|export)\b[^;]*?\bfrom\s*"(\.{1,2}/[^"]+)"|^\s*import\s*"(\.{1,2}/[^"]+)"', re.M
)
NOT_MODIFIED = 304
TEMPLATES = Jinja2Templates(directory=WEB_DIR / "templates")
LANGUAGE_COOKIE = "cl_lang"  # the language the user chose: the first paint is in it (set by shell/i18n.js)

# The sections of a project, in the order of the sidebar (each has an icon in templates/_icons.html and a name
# ``area.<section>`` in the texts). The router in ``static/js/shell/routes.js`` lists the same names.
PROJECT_SECTIONS: tuple[str, ...] = ("overview", "data", "label", "models", "evaluate", "settings")

# Python reads the type of a file from the registry on Windows, where an editor can leave ``.js`` as
# ``text/plain``; a browser refuses a module script with that type. These types are fixed here.
for _extension, _type in ((".js", "text/javascript"), (".css", "text/css"), (".json", "application/json")):
    mimetypes.add_type(_type, _extension)

router = APIRouter()


def static_build() -> str:
    """Name the current state of the static files, for the addresses the page loads them from.

    The name changes whenever a file is added, removed or written (its size or time changes), so a browser
    never mixes old and new copies.

    Returns:
        Twelve hexadecimal digits.
    """
    digest = hashlib.sha1(usedforsecurity=False)
    for path in sorted(STATIC_DIR.rglob("*")):
        if path.is_file():
            info = path.stat()
            digest.update(
                f"{path.relative_to(STATIC_DIR).as_posix()}:{info.st_size}:{info.st_mtime_ns};".encode()
            )
    return digest.hexdigest()[:BUILD_DIGITS]


@lru_cache(maxsize=1)
def current_build() -> str:
    """Give the build of this run: the files are read once, since they do not change while the app runs.

    Walking the static folder on every request of the page made the first paint wait for hundreds of file
    checks (seconds on a slow disk).

    Returns:
        The same name as ``static_build`` gave when the app started.
    """
    return static_build()


class RevalidatedStaticFiles(CachedFiles):
    """Static files at their plain address, which the browser must check again before using a copy it kept.

    ``no-cache`` keeps the copies but makes the browser ask first; an unchanged file costs a 304 answer (the
    files carry ``ETag`` and ``Last-Modified``). An address with the exact ``v=<build>`` parameter (the
    stylesheets and the first script of the page; not ``nov=1`` or an empty ``v=``) names one state of the
    files, so its copy is kept for a year without asking.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve a static file with the cache header of its address.

        Args:
            path: the path of the file under the static folder.
            scope: the ASGI scope of the request.

        Returns:
            The response of :class:`CachedFiles` with the cache header added.
        """
        response = await super().get_response(path, scope)
        versioned = "v" in parse_qs(scope.get("query_string", b"").decode("latin-1"))
        response.headers["Cache-Control"] = CACHE_FOREVER if versioned else "no-cache"
        return response


class VersionedStaticFiles(CachedFiles):
    """Static files under ``/static/v/<build>/``: the modules of the page, kept by the browser for a year.

    The modules import each other by relative addresses, so once the page loads ``main.js`` from
    ``/static/v/<build>/js/``, every module comes from the same build and an update changes all the addresses
    at once. The build part only names the state; the file served is the current one.
    """

    def get_path(self, scope: Scope) -> str:
        """Give the path of the file asked for, without its build part.

        Args:
            scope: the ASGI scope of the request.

        Returns:
            The path under the static folder (empty when the address has no file after the build).
        """
        parts = PurePath(super().get_path(scope)).parts
        return str(PurePath(*parts[1:])) if len(parts) > 1 else ""

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve a static file with a long immutable cache.

        Args:
            path: the path of the file under the static folder.
            scope: the ASGI scope of the request.

        Returns:
            The response of :class:`CachedFiles` with the cache header added.
        """
        response = await super().get_response(path, scope)
        if response.status_code == HTTP_OK:
            response.headers["Cache-Control"] = CACHE_FOREVER
        return response


@cache
def static_files(root: Path) -> frozenset[Path]:
    """List every file under the static folder with one walk of the disk, kept for the run.

    Args:
        root: the static folder, already resolved.

    Returns:
        The paths of its files.
    """
    return frozenset(Path(folder, name) for folder, _, names in os.walk(root) for name in names)


@cache
def direct_imports(module: Path) -> tuple[Path, ...]:
    """Read a module once and list the files it imports with a static ``import`` (``import()`` is left out).

    The result is kept per module, so the walks of the shell and of every page share one read of each file;
    whether an imported file exists is looked up in the one walk of the static folder (``static_files``).

    Args:
        module: the path of the module, already resolved.

    Returns:
        The paths of the imported files that exist, normalised without touching the disk for each one.
    """
    found = []
    existing = static_files(STATIC_DIR.resolve())
    for match in STATIC_IMPORT.finditer(module.read_text(encoding="utf-8")):
        target = Path(os.path.normpath(module.parent / (match[1] or match[2])))
        if target in existing:
            found.append(target)
    return tuple(found)


def imported_modules(start: Path) -> set[Path]:
    """Find the modules a module imports, directly or through another one (``import()`` is left out).

    Args:
        start: the path of the module, already resolved.

    Returns:
        The paths of the modules, without ``start`` itself.
    """
    seen = {start}
    pending = [start]
    while pending:
        for target in direct_imports(pending.pop()):
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return seen - {start}


@lru_cache(maxsize=1)
def first_modules() -> tuple[str, ...]:
    """List the modules ``main.js`` imports, directly or through another one, for the page to ask for at once.

    Without the list the browser finds them one level of imports at a time, a wait per level before the first
    screen is drawn. The pages of the sections (read with ``import()`` when their address opens) are left out.

    Returns:
        The paths under the static folder, sorted, without ``main.js`` itself.
    """
    root = STATIC_DIR.resolve()
    return tuple(sorted(path.relative_to(root).as_posix() for path in imported_modules(root / MAIN_MODULE)))


@lru_cache(maxsize=1)
def page_modules() -> dict[str, tuple[str, ...]]:
    """List, for each page of a section, the modules it imports that the shell has not read already.

    ``main.js`` asks for them at once when the address of the page opens, instead of the browser finding them
    one level of imports at a time after the page module arrives.

    Returns:
        The modules of each page module that imports some, as paths under the static folder, sorted.
    """
    root = STATIC_DIR.resolve()
    shell = {root / module for module in first_modules()}
    found: dict[str, tuple[str, ...]] = {}
    for page in sorted((root / PAGES_FOLDER).glob("*.js")):
        modules = imported_modules(page) - shell
        if modules:
            found[page.relative_to(root).as_posix()] = tuple(
                sorted(path.relative_to(root).as_posix() for path in modules)
            )
    return found


def warm() -> None:
    """Prepare what the first page needs, so the first visit does not pay for it.

    Reads the static folder, compiles the template of the shell and writes the texts of every language; the
    app does it while it starts, before it answers its health check.
    """
    current_build()
    page_modules()
    TEMPLATES.get_template("index.html")
    for lang in LANGUAGES:
        texts(lang)
        dictionary(lang)


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    """Serve the shell of the interface.

    Args:
        request: the request; the language the user chose (kept in a cookie by the script) or else its
            ``Accept-Language`` picks the language of the first paint.

    Returns:
        The HTML page; the script then applies the language and theme the user chose.
    """
    saved = request.cookies.get(LANGUAGE_COOKIE)
    lang = saved if saved in LANGUAGES else request_language(request)
    context = {
        "lang": lang,
        "t": texts(lang),
        "sections": PROJECT_SECTIONS,
        "version": __version__,
        "build": current_build(),
        "versioned": VERSIONED_PREFIX,
        "preload": first_modules(),
        "page_modules": page_modules(),
    }
    response = TEMPLATES.TemplateResponse(request, "index.html", context)
    response.headers["Cache-Control"] = "no-cache"  # the page names the build: it is always read again
    return response


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    """Serve the icon of the application for a browser that asks for ``/favicon.ico``.

    Returns:
        The same SVG the page declares in its ``<link rel="icon">``.
    """
    return FileResponse(
        STATIC_DIR / "favicon.svg", media_type="image/svg+xml", headers={"Cache-Control": "no-cache"}
    )


@lru_cache(maxsize=len(LANGUAGES))
def dictionary(lang: str) -> tuple[bytes, str]:
    """Write the texts of one language once per run, with the tag that names this copy of them.

    Args:
        lang: a language in ``LANGUAGES``.

    Returns:
        The JSON body and its ``ETag`` (the texts only change when the app is updated and started again).
    """
    body = json.dumps(texts(lang), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return body, f'"{hashlib.sha1(body, usedforsecurity=False).hexdigest()}"'


@router.get("/api/i18n/{lang}")
def get_texts(lang: Literal["pt", "en"], request: Request) -> Response:
    """Give the texts of the interface in one language.

    The browser keeps its copy and asks again with ``If-None-Match``: an unchanged dictionary costs a 304 with
    no body instead of the whole file on every load.

    Args:
        lang: ``pt`` or ``en`` (anything else is the error ``invalid_request``).
        request: the request.

    Returns:
        The map of text key to text, plural forms as ``key.one`` / ``key.other``; 304 when the copy the
        browser holds is the current one.
    """
    body, tag = dictionary(lang)
    headers = {"ETag": tag, "Cache-Control": "no-cache"}
    if tag in request.headers.get("if-none-match", ""):
        return Response(status_code=NOT_MODIFIED, headers=headers)
    return Response(body, media_type="application/json", headers=headers)
