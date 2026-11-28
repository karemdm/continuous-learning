"""The pages of the interface: the shell served at ``/`` and the texts of the interface.

The shell is one HTML page (``templates/base.html`` and ``index.html``) with plain CSS and ES modules under
``static/`` (no build step, no CDN). The texts of the page are written in the language of the request, and the
script reads the same texts from ``GET /api/i18n/{lang}`` to translate the page when the language changes.
The texts come from the route, not from a copy under ``static/``, so ``i18n/*.json`` stays the only source.
"""

import mimetypes
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from continuous_learning import __version__
from continuous_learning.errors import texts
from continuous_learning.web.errors import request_language

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
TEMPLATES = Jinja2Templates(directory=WEB_DIR / "templates")

# Areas shown in the navigation of release 0.1, in order (each has an icon in templates/_icons.html).
# Learn, Review and Evolve have colours in the tokens but no screen yet, so they are not listed.
ACTIVE_AREAS: tuple[str, ...] = ("projects", "data", "label", "settings")

# Python reads the type of a file from the registry on Windows, where an editor can leave ``.js`` as
# ``text/plain``; a browser refuses a module script with that type. These types are fixed here.
for _extension, _type in ((".js", "text/javascript"), (".css", "text/css"), (".json", "application/json")):
    mimetypes.add_type(_type, _extension)

router = APIRouter()


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    """Serve the shell of the interface.

    Args:
        request: the request; its ``Accept-Language`` picks the language of the first paint.

    Returns:
        The HTML page; the script then applies the language and theme the user chose.
    """
    lang = request_language(request)
    context = {"lang": lang, "t": texts(lang), "areas": ACTIVE_AREAS, "version": __version__}
    return TEMPLATES.TemplateResponse(request, "index.html", context)


@router.get("/api/i18n/{lang}")
def get_texts(lang: Literal["pt", "en"]) -> dict[str, str]:
    """Give the texts of the interface in one language.

    Args:
        lang: ``pt`` or ``en`` (anything else is the error ``invalid_request``).

    Returns:
        The map of text key to text, plural forms as ``key.one`` / ``key.other``.
    """
    return texts(lang)
