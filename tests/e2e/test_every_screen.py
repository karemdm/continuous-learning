"""Every screen opens without console errors, and the Portuguese screens keep no English text."""

import json
import uuid

import pytest
from tests.e2e.helpers import TYPE_LABELS, TYPES, api_project, create_project, go, make_images

from continuous_learning.paths import PACKAGE_DIR
from continuous_learning.projects.project_models import DEFECT_NAME, NORMAL_NAME

pytestmark = pytest.mark.e2e

APP_SCREENS = [
    "/projects",
    "/activity",
    "/settings",
    "/settings/shortcuts",
    "/settings/templates",
    "/settings/components",
    "/settings/storage",
    "/settings/trash",
]
PROJECT_SCREENS = [
    "overview",
    "data",
    "label",
    "models/train",
    "models/runs",
    "models/versions",
    "evaluate",
    "settings",
]
LEAF_TEXTS = """() => [...document.querySelectorAll('#view *, .sidebar *, header *')]
    .filter((el) => el.children.length === 0 && el.offsetParent !== null)
    .map((el) => (el.textContent || '').trim())
    .filter((text) => text.length > 0)"""


def screens(project):
    """List every screen of the application and of a project, as routes."""
    return APP_SCREENS + [f"/p/{project}/{section}" for section in PROJECT_SCREENS]


def open_screen(page, server, route):
    """Open a screen and wait until it has stopped loading."""
    go(page, server, route)
    page.locator("#view .view-page").first.wait_for()
    page.wait_for_function("() => !document.querySelector('#view').innerText.includes('Loading')")


def english_only_texts():
    """Give the English texts that the Portuguese file writes differently (a bug when seen in Portuguese)."""
    english = json.loads((PACKAGE_DIR / "i18n" / "en.json").read_text(encoding="utf-8"))
    portuguese = json.loads((PACKAGE_DIR / "i18n" / "pt.json").read_text(encoding="utf-8"))
    class_names = {NORMAL_NAME, DEFECT_NAME}  # class names are data and show as typed in any language
    return {
        text for key, text in english.items() if len(text) > 3 and portuguese.get(key, text) != text
    } - class_names


@pytest.mark.parametrize("annotation_type", TYPES)
def test_a_project_of_each_type_can_be_created(page, server, annotation_type):
    name = f"Only {annotation_type} {uuid.uuid4().hex[:6]}"
    create_project(page, server, name, (annotation_type,))
    page.get_by_role("heading", name=name).wait_for()
    assert TYPE_LABELS[annotation_type] in page.locator("main").inner_text()


def test_no_screen_logs_an_error(page, server, tmp_path):
    project = api_project(server, "E2E screens", {"classification": ["cat"]}, make_images(tmp_path, 3))
    for route in screens(project):
        open_screen(page, server, route)
        assert not page.errors, f"{route}: {page.errors}"


def test_no_portuguese_screen_shows_an_english_text(page, server, tmp_path):
    project = api_project(server, "E2E portugues", {"classification": ["cat"]}, make_images(tmp_path, 3))
    go(page, server, "/projects")
    page.get_by_role("button", name="PT", exact=True).click()
    english = english_only_texts()
    for route in screens(project):
        open_screen(page, server, route)
        shown = set(page.evaluate(LEAF_TEXTS))
        assert len(shown) > 5, route
        assert not shown & english, f"{route}: {sorted(shown & english)}"
