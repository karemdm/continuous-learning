"""The first steps of a person: create a project, add classes, import images, label and read the counts."""

import re
import uuid

import pytest
from tests.e2e.helpers import (
    TYPE_LABELS,
    TYPES,
    choose_type,
    eventually,
    go,
    image_name,
    make_images,
    summary,
    wait_for_hash,
)

pytestmark = pytest.mark.e2e


def create_project(page, server, name):
    go(page, server, "/projects")
    page.get_by_role("button", name="Create my first project").or_(
        page.get_by_role("button", name="New project")
    ).first.click()
    page.fill("#np-name", name)
    for annotation_type in TYPES:
        page.locator(f"input[name=np-type][value={annotation_type}]").check()
    page.get_by_role("button", name="Create project").click()
    wait_for_hash(page, "/overview")


def add_class(page, annotation_type, name):
    choose_type(page, annotation_type)
    page.get_by_label("New class name").fill(name)
    with page.expect_response(lambda reply: reply.request.method == "POST" and "/classes" in reply.url):
        page.get_by_role("button", name="Add class").click()


def test_a_person_creates_a_project_adds_classes_imports_and_labels(page, server, tmp_path):
    name = f"First steps {uuid.uuid4().hex[:6]}"
    create_project(page, server, name)
    page.get_by_role("heading", name=name).wait_for()
    page.get_by_role("button", name="Add classes").first.click()
    wait_for_hash(page, "/settings")
    add_class(page, "classification", "cat")
    add_class(page, "classification", "dog")
    for annotation_type in ("detection", "segmentation"):
        add_class(page, annotation_type, "thing")
    choose_type(page, "classification")

    go(page, server, page.url.split("#")[1].replace("/settings", "/data"))
    page.get_by_role("button", name="Choose files to import").wait_for()
    page.set_input_files("#file-input", [str(path) for path in make_images(tmp_path / "imgs", 6)])
    page.locator("dialog[open]").get_by_role("button", name="Add images").click()
    page.get_by_text("Import finished: 6 added.").wait_for()
    assert page.locator("li.thumb").count() == 6

    go(page, server, page.url.split("#")[1].replace("/data", "/label"))
    page.locator(".canvas-img").wait_for()
    first = image_name(page)
    page.keyboard.press("1")
    page.get_by_text("1 of 6 labeled").wait_for()
    assert image_name(page) != first  # the next image is on screen after labeling
    page.keyboard.press("2")
    page.get_by_text("2 of 6 labeled").wait_for()
    project = re.search(r"/p/(p\d+)/", page.url).group(1)
    eventually(lambda: summary(server, project, "classification")["labeled"] == 2)

    go(page, server, page.url.split("#")[1].split("/label")[0] + "/overview")
    page.get_by_text("2 / 6").wait_for()
    assert TYPE_LABELS["classification"] in page.locator("main").inner_text()
