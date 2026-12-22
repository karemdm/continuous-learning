"""The counts of Overview, Data and Label agree after each change, and the arrows move between images."""

import re

import pytest
from tests.e2e.helpers import api_project, eventually, go, make_images, position, summary

pytestmark = pytest.mark.e2e


def read_counts(page, server, project):
    """Read "labeled of total" on Overview, Data and Label.

    Returns:
        The three pairs, in that order, each as ``(labeled, total)``.
    """
    pairs = []
    for section, pattern in (
        ("overview", r"Labeled\s+(\d+) / (\d+)"),
        ("data", r"(\d+) of (\d+) labeled"),
        ("label", r"(\d+) of (\d+) labeled"),
    ):
        go(page, server, f"/p/{project}/{section}")
        page.locator("#view .view-page").first.wait_for()
        eventually(lambda pattern=pattern: re.search(pattern, page.locator("main").inner_text()))
        found = re.search(pattern, page.locator("main").inner_text())
        pairs.append((int(found.group(1)), int(found.group(2))))
    return pairs


def test_the_three_screens_agree_after_labeling_and_removing_a_label(page, server, tmp_path):
    project = api_project(server, "E2E agree", {"classification": ["cat", "dog"]}, make_images(tmp_path, 4))
    assert read_counts(page, server, project) == [(0, 4)] * 3

    page.reload()  # read_counts ended on this address: going to it again draws nothing
    page.locator(".canvas-img").wait_for()
    assert position(page) == 1
    for done in (1, 2):
        page.keyboard.press("1")
        page.get_by_text(f"{done} of 4 labeled").wait_for()
    eventually(lambda: summary(server, project, "classification")["labeled"] == 2)
    assert read_counts(page, server, project) == [(2, 4)] * 3

    go(page, server, f"/p/{project}/label?segment=labeled")
    page.locator(".canvas-img").wait_for()
    page.get_by_role("button", name="Remove label").click()
    eventually(lambda: summary(server, project, "classification")["labeled"] == 1)
    assert read_counts(page, server, project) == [(1, 4)] * 3


def test_the_arrows_move_between_images(page, server, tmp_path):
    project = api_project(server, "E2E arrows", {"classification": ["cat"]}, make_images(tmp_path, 4))
    go(page, server, f"/p/{project}/label")
    page.locator(".canvas-img").wait_for()
    assert position(page) == 1
    page.keyboard.press("ArrowRight")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('2 of')")
    page.keyboard.press("ArrowRight")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('3 of')")
    page.keyboard.press("ArrowLeft")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('2 of')")
    page.keyboard.press("End")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('4 of')")
    page.keyboard.press("Home")
    page.wait_for_function("() => document.querySelector('#label-position').textContent.startsWith('1 of')")
