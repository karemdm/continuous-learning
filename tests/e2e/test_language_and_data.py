"""The language switch, the selection of the Data grid and the counts of Overview."""

import re

import pytest
from tests.e2e.helpers import api_project, eventually, go, make_images, position, summary

pytestmark = pytest.mark.e2e


def test_the_language_switch_translates_the_screen_and_is_kept(page, server, tmp_path):
    project = api_project(server, "E2E language", {"classification": ["cat"]}, make_images(tmp_path, 3))
    go(page, server, f"/p/{project}/overview")
    page.get_by_role("link", name="Overview").first.wait_for()
    page.get_by_role("button", name="PT", exact=True).click()
    page.get_by_role("link", name="Visão geral").first.wait_for()
    assert page.locator("html").get_attribute("lang") == "pt-BR"
    assert page.get_by_role("link", name="Overview").count() == 0
    assert "Add classes" not in page.locator("main").inner_text()

    page.reload()
    page.get_by_role("link", name="Visão geral").first.wait_for()
    page.get_by_role("button", name="EN", exact=True).click()
    page.get_by_role("link", name="Overview").first.wait_for()
    assert page.locator("html").get_attribute("lang") == "en"
    assert page.get_by_role("link", name="Visão geral").count() == 0


def test_select_all_and_clear_selection_in_the_data_grid(page, server, tmp_path):
    project = api_project(server, "E2E select", {"classification": ["cat"]}, make_images(tmp_path, 5))
    go(page, server, f"/p/{project}/data")
    page.locator("li.thumb").first.wait_for()
    assert page.locator("li.thumb[aria-selected=true]").count() == 0
    page.get_by_role("button", name=re.compile("Select all")).click()
    page.locator("li.thumb[aria-selected=true]").nth(4).wait_for()
    assert page.locator("li.thumb[aria-selected=true]").count() == 5
    # every shown image is selected: the select-all button turns into Clear in place, the bar's Clear hides
    assert page.locator("#selection-clear").is_hidden()
    page.get_by_role("button", name="Clear selection").click()
    page.wait_for_function("document.querySelectorAll('li.thumb[aria-selected=true]').length === 0")


def test_overview_counts_follow_the_labels(page, server, tmp_path):
    project = api_project(server, "E2E counts", {"classification": ["cat", "dog"]}, make_images(tmp_path, 4))
    go(page, server, f"/p/{project}/label")
    page.locator(".canvas-img").wait_for()
    position(page)  # the first image is loaded: a key now has an image to label
    page.keyboard.press("1")
    page.get_by_text("1 of 4 labeled").wait_for()
    eventually(lambda: summary(server, project, "classification")["labeled"] == 1)

    go(page, server, f"/p/{project}/overview")
    pattern = r"Images\s+4\s+Labeled\s+1 / 4\s+Classes\s+2"
    eventually(lambda: re.search(pattern, page.locator("main").inner_text()), seconds=60)
    go(page, server, f"/p/{project}/data")
    text = "4 images · 1 task · 1 of 4 labeled"
    eventually(lambda: text in page.locator("main").inner_text(), seconds=60)
