"""Navigation memory: Back, Forward and reload bring the same image and the same segment of Label."""

import pytest
from tests.e2e.helpers import (
    api_project,
    eventually,
    go,
    image_name,
    make_images,
    position,
    summary,
    wait_for_hash,
)

pytestmark = pytest.mark.e2e


def label_some(page, server, project, count):
    """Label ``count`` images with the first class, so the Labeled segment has them."""
    for done in range(1, count + 1):
        page.keyboard.press("1")
        page.get_by_text(f"{done} of 6 labeled").wait_for()
    eventually(lambda: summary(server, project, "classification")["labeled"] == count)


def test_back_forward_and_reload_keep_the_image_and_the_segment(page, server, tmp_path):
    project = api_project(server, "E2E nav", {"classification": ["cat", "dog"]}, make_images(tmp_path, 6))
    go(page, server, f"/p/{project}/label")
    page.locator(".canvas-img").wait_for()
    assert position(page) == 1  # the first image is loaded: a key now has an image to label
    label_some(page, server, project, 3)
    page.locator(".review-segment.is-labeled").click()
    wait_for_hash(page, "segment=labeled")
    page.get_by_label("Next image (right arrow)").click()
    wait_for_hash(page, "at=1")
    seen = (position(page), image_name(page), page.url)
    assert seen[0] == 2

    page.get_by_role("link", name="Data").first.click()
    wait_for_hash(page, "/data")
    page.go_back()
    page.locator(".canvas-img").wait_for()
    assert (position(page), image_name(page), page.url) == seen
    assert page.locator(".review-segment.is-labeled").get_attribute("aria-checked") == "true"

    page.go_forward()
    wait_for_hash(page, "/data")
    page.go_back()
    page.locator(".canvas-img").wait_for()
    assert (position(page), image_name(page), page.url) == seen

    page.reload()
    page.locator(".canvas-img").wait_for()
    assert (position(page), image_name(page), page.url) == seen


def test_an_image_opened_from_the_lightbox_is_the_one_label_shows(page, server, tmp_path):
    project = api_project(server, "E2E open", {"classification": ["cat"]}, make_images(tmp_path, 5))
    go(page, server, f"/p/{project}/data")
    thumb = page.locator("li.thumb").nth(2)
    thumb.wait_for()
    thumb.dblclick()
    page.get_by_role("button", name="Next image").click()
    page.get_by_role("dialog").get_by_role("button", name="Open in Label").click()
    wait_for_hash(page, "/label")
    page.locator(".canvas-img").wait_for()
    assert image_name(page) == "img3.png"
    assert position(page) == 4
