"""The pages of the interface: the shell served at ``/`` and the texts of the interface.

The shell is one HTML page (``templates/base.html`` and ``index.html``) with plain CSS and ES modules under
``static/`` (no build step, no CDN). The texts of the page are written in the language of the request, and the
script reads the same texts from ``GET /api/i18n/{lang}`` to translate the page when the language changes.
The texts come from the route, not from a copy under ``static/``, so ``i18n/*.json`` stays the only source.
"""

import mimetypes
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.responses import Response
from starlette.types import Scope

from continuous_learning import __version__
from continuous_learning.core.errors import texts
from continuous_learning.paths import WEB_DIR
from continuous_learning.web.errors import request_language

STATIC_DIR = WEB_DIR / "static"
TEMPLATES = Jinja2Templates(directory=WEB_DIR / "templates")

# The sections of a project, in the order of the sidebar (each has an icon in templates/_icons.html and a name
# ``area.<section>`` in the texts). The router in ``static/js/shell/routes.js`` lists the same names.
PROJECT_SECTIONS: tuple[str, ...] = ("overview", "data", "label", "models", "evaluate", "settings")

# Python reads the type of a file from the registry on Windows, where an editor can leave ``.js`` as
# ``text/plain``; a browser refuses a module script with that type. These types are fixed here.
for _extension, _type in ((".js", "text/javascript"), (".css", "text/css"), (".json", "application/json")):
    mimetypes.add_type(_type, _extension)

router = APIRouter()


class RevalidatedStaticFiles(StaticFiles):
    """Static files the browser must check again before using a copy it kept.

    The modules import each other without a version in the URL, so a browser that kept old copies after an
    update could run old and new modules together. ``no-cache`` keeps the copies but makes the browser ask
    first; an unchanged file costs a 304 answer (the files carry ``ETag`` and ``Last-Modified``).
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve a static file with ``Cache-Control: no-cache``.

        Args:
            path: the path of the file under the static folder.
            scope: the ASGI scope of the request.

        Returns:
            The response of :class:`StaticFiles` with the cache header added.
        """
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    """Serve the shell of the interface.

    Args:
        request: the request; its ``Accept-Language`` picks the language of the first paint.

    Returns:
        The HTML page; the script then applies the language and theme the user chose.
    """
    lang = request_language(request)
    context = {"lang": lang, "t": texts(lang), "sections": PROJECT_SECTIONS, "version": __version__}
    return TEMPLATES.TemplateResponse(request, "index.html", context)


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    """Serve the icon of the application for a browser that asks for ``/favicon.ico``.

    Returns:
        The same SVG the page declares in its ``<link rel="icon">``.
    """
    return FileResponse(
        STATIC_DIR / "favicon.svg", media_type="image/svg+xml", headers={"Cache-Control": "no-cache"}
    )


@router.get("/api/i18n/{lang}")
def get_texts(lang: Literal["pt", "en"]) -> dict[str, str]:
    """Give the texts of the interface in one language.

    Args:
        lang: ``pt`` or ``en`` (anything else is the error ``invalid_request``).

    Returns:
        The map of text key to text, plural forms as ``key.one`` / ``key.other``.
    """
    return texts(lang)
