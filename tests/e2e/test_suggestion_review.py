"""The review of suggested boxes and shapes: walking through them, accepting, rejecting and undoing."""

import pytest
from tests.e2e.helpers import eventually, go, image_name, position, summary, wait_for_hash

pytestmark = pytest.mark.e2e

KINDS = {"boxes": "detection", "shapes": "segmentation"}
IMAGES_WITH_SUGGESTIONS = 3  # the seed gives none to the fourth


def open_review(page, info, project):
    """Open the segment of the images to review and wait for the first suggestions to be drawn."""
    go(page, info, f"/p/{project}/label?segment=review")
    page.locator(".sg-box").first.wait_for()


def drawn(page):
    """Count the suggestions drawn over the image."""
    return page.locator(".sg-box").count()


def selected(page):
    """Give the id of the selected suggestion."""
    return page.locator(".sg-box.is-selected").get_attribute("data-sg")


def objects(info, project, annotation_type):
    """Count the boxes or shapes the server holds as labels."""
    return sum(summary(info, project, annotation_type)["boxes_per_class"].values())


def waiting(info, project, annotation_type):
    """Count the images whose suggestions wait for an answer."""
    return summary(info, project, annotation_type)["suggestions"]["to_review"]


@pytest.mark.parametrize("kind", KINDS)
def test_the_arrows_walk_the_images_to_review_and_stop_at_the_ends(page, review_server, kind):
    info, projects = review_server
    open_review(page, info, projects[f"{kind}_more"])
    assert (position(page), drawn(page), selected(page)) == (1, 2, "s1")
    first = image_name(page)
    page.keyboard.press("ArrowLeft")  # nothing before the first image
    assert (position(page), image_name(page)) == (1, first)
    page.keyboard.press("ArrowRight")
    page.wait_for_function("() => document.querySelectorAll('.sg-box').length === 1")
    assert (position(page), selected(page)) == (2, "s1")
    page.keyboard.press("End")
    page.wait_for_function("() => /^3/.test(document.querySelector('#label-position').textContent)")
    page.keyboard.press("ArrowRight")  # nothing after the last image
    assert position(page) == IMAGES_WITH_SUGGESTIONS
    page.keyboard.press("Home")
    page.wait_for_function("() => /^1/.test(document.querySelector('#label-position').textContent)")
    assert image_name(page) == first


@pytest.mark.parametrize("kind", KINDS)
def test_a_suggestion_is_accepted_undone_and_rejected(page, review_server, kind):
    info, projects = review_server
    annotation_type, project = KINDS[kind], projects[kind]
    open_review(page, info, project)
    assert waiting(info, project, annotation_type) == IMAGES_WITH_SUGGESTIONS
    page.keyboard.press("a")  # the selected suggestion becomes a label, the next one is selected
    page.wait_for_function("() => document.querySelectorAll('.sg-box').length === 1")
    eventually(lambda: objects(info, project, annotation_type) == 1)
    assert selected(page) == "s2"
    page.keyboard.press("Control+z")
    page.wait_for_function("() => document.querySelectorAll('.sg-box').length === 2")
    eventually(lambda: objects(info, project, annotation_type) == 0)
    page.keyboard.press("x")
    page.wait_for_function("() => document.querySelectorAll('.sg-box').length === 1")
    assert objects(info, project, annotation_type) == 0
    page.keyboard.press("Control+z")
    page.wait_for_function("() => document.querySelectorAll('.sg-box').length === 2")
    page.keyboard.press("x")
    page.keyboard.press("x")  # the image has no suggestion left: the next image to review comes up
    page.wait_for_function("() => /^1/.test(document.querySelector('#label-position').textContent)")
    eventually(lambda: waiting(info, project, annotation_type) == IMAGES_WITH_SUGGESTIONS - 1)
    assert objects(info, project, annotation_type) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_reload_keeps_the_image_and_the_hidden_state_is_not_kept(page, review_server, kind):
    info, projects = review_server
    open_review(page, info, projects[f"{kind}_more"])
    page.keyboard.press("ArrowRight")
    wait_for_hash(page, "at=1")
    name = image_name(page)
    page.keyboard.press("h")  # a tap hides every suggestion
    page.locator("[data-layer=suggestions].is-peek").wait_for(state="attached")
    page.reload()
    page.locator(".sg-box").first.wait_for()
    assert (image_name(page), position(page)) == (name, 2)
    assert page.locator("[data-layer=suggestions].is-peek").count() == 0
