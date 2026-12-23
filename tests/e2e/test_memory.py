"""Where Label, Data and Curation leave the person: Geometry issues and back, Open in Label and back."""

import re

import pytest
from tests.e2e.helpers import (
    api_box,
    api_project,
    eventually,
    go,
    image_name,
    make_images,
    position,
    wait_for_hash,
)

pytestmark = pytest.mark.e2e

BIG_BOX = [0.2, 0.2, 0.4, 0.4]
TINY_BOX = [0.5, 0.5, 0.01, 0.01]  # far under the smallest object the geometry checks accept


def labeled_boxes_project(server, tmp_path, name):
    """Make a detection project of five images; images 2 to 4 are labeled (the third has a tiny box)."""
    project = api_project(server, name, {"detection": ["thing"]}, make_images(tmp_path, 5))
    for image, bbox in (("img1.png", BIG_BOX), ("img2.png", TINY_BOX), ("img3.png", BIG_BOX)):
        api_box(server, project, image, bbox)
    return project


def test_geometry_issues_and_back_return_to_the_image_that_was_open(page, server, tmp_path):
    project = labeled_boxes_project(server, tmp_path, "E2E geometry")
    go(page, server, f"/p/{project}/label?segment=labeled")
    page.locator(".canvas-img").wait_for()
    page.keyboard.press("End")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('3 of')")
    assert image_name(page) == "img3.png"

    chip = page.locator("button.label-issues-open")
    chip.click()
    page.wait_for_function("() => document.querySelector('#label-name').textContent === 'img2.png'")
    assert (position(page), chip.get_attribute("aria-pressed")) == (1, "true")
    page.wait_for_function("() => /^1 of 1/.test(document.querySelector('#label-position').textContent)")

    chip.click()
    page.wait_for_function("() => document.querySelector('#label-name').textContent === 'img3.png'")
    assert (position(page), chip.get_attribute("aria-pressed")) == (3, "false")
    assert page.locator(".review-segment.is-labeled").get_attribute("aria-checked") == "true"


def test_the_lightbox_arrows_and_keys_walk_the_images(page, server, tmp_path):
    project = api_project(server, "E2E lightbox", {"classification": ["cat"]}, make_images(tmp_path, 4))
    go(page, server, f"/p/{project}/data")
    page.locator("li.thumb").nth(1).dblclick()
    dialog = page.get_by_role("dialog")
    title = dialog.locator(".lightbox-title")
    assert title.inner_text() == "img1.png"
    dialog.get_by_role("button", name="Next image").click()
    page.wait_for_function("() => document.querySelector('.lightbox-title').textContent === 'img2.png'")
    page.keyboard.press("ArrowRight")
    page.wait_for_function("() => document.querySelector('.lightbox-title').textContent === 'img3.png'")
    assert "4 of 4" in dialog.locator(".lightbox-meta").inner_text()
    dialog.get_by_role("button", name="Previous image").click()
    page.wait_for_function("() => document.querySelector('.lightbox-title').textContent === 'img2.png'")
    page.keyboard.press("ArrowLeft")
    page.wait_for_function("() => document.querySelector('.lightbox-title').textContent === 'img1.png'")
    page.keyboard.press("Escape")
    dialog.wait_for(state="detached")


def test_data_remembers_the_segment_and_the_image_opened_in_label(page, server, tmp_path):
    project = labeled_boxes_project(server, tmp_path, "E2E data memory")
    go(page, server, f"/p/{project}/data")
    page.locator("li.thumb").first.wait_for()
    page.locator(".review-segment.is-labeled").click()
    wait_for_hash(page, "segment=labeled")
    page.wait_for_function("() => document.querySelectorAll('li.thumb').length === 3")
    page.locator("li.thumb").nth(2).dblclick()
    page.get_by_role("dialog").get_by_role("button", name="Open in Label").click()
    wait_for_hash(page, "/label")
    page.locator(".canvas-img").wait_for()
    assert image_name(page) == "img3.png"

    page.go_back()
    wait_for_hash(page, "/data")
    page.wait_for_function("() => document.querySelectorAll('li.thumb').length === 3")
    assert page.locator(".review-segment.is-labeled").get_attribute("aria-checked") == "true"
    page.wait_for_function("() => document.querySelectorAll('li.thumb[aria-selected=true]').length === 1")
    assert page.locator("li.thumb").nth(2).get_attribute("aria-selected") == "true"


def test_curation_open_in_label_comes_back_to_the_check_and_the_image(page, server, tmp_path):
    project = api_project(server, "E2E curation", {"classification": ["cat"]}, make_images(tmp_path, 4))
    go(page, server, f"/p/{project}/data?tab=curation")
    page.get_by_role("button", name=re.compile("Blurry")).first.click()
    page.get_by_role(
        "button", name="Check the images"
    ).click()  # plain pictures have no detail: all are blurry
    page.get_by_role("button", name="Select the 4 images").click()
    page.get_by_role("button", name="View images").click()
    page.locator("li.thumb").nth(2).wait_for()
    page.locator("li.thumb").nth(2).click()
    page.get_by_role("dialog").get_by_role("button", name="Open in Label").click()
    wait_for_hash(page, "/label")
    page.locator(".canvas-img").wait_for()
    assert (image_name(page), position(page)) == ("img2.png", 3)

    page.go_back()
    wait_for_hash(page, "tab=curation")
    dialog = page.get_by_role("dialog")
    dialog.locator(".lightbox-title").wait_for()
    eventually(lambda: dialog.locator(".lightbox-title").inner_text() == "img2.png")
