"""Labeling in each annotation type: the keys of classification, a box, a polygon and the anomaly levels."""

import pytest
from tests.e2e.helpers import api_project, eventually, go, make_images, summary

pytestmark = pytest.mark.e2e


def open_label(page, server, project):
    go(page, server, f"/p/{project}/label")
    page.locator(".canvas-img").wait_for()
    page.wait_for_timeout(500)  # the canvas lays its image out


def stage(page):
    """Give the box of the picture on screen."""
    return page.locator(".canvas-img").bounding_box()


def boxes(server, project):
    """Count the boxes the server holds."""
    return sum(summary(server, project, "detection")["boxes_per_class"].values())


def draw_box(page):
    """Drag a box over the picture and wait for the interface to say it was added."""
    box = stage(page)
    page.mouse.move(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5, steps=5)
    page.mouse.move(box["x"] + box["width"] * 0.7, box["y"] + box["height"] * 0.6, steps=5)
    page.mouse.up()
    page.get_by_text("Box added.").wait_for()


def test_classification_keys_label_and_move_on(page, server, tmp_path):
    project = api_project(server, "E2E classes", {"classification": ["cat", "dog"]}, make_images(tmp_path, 4))
    open_label(page, server, project)
    first = page.locator("#label-name").inner_text()
    page.keyboard.press("1")
    page.get_by_text("1 of 4 labeled").wait_for()
    assert page.locator("#label-name").inner_text() != first
    page.keyboard.press("2")
    page.get_by_text("2 of 4 labeled").wait_for()
    counts = summary(server, project, "classification")["per_class"]
    assert sorted(counts.values()) == [1, 1]


def test_a_box_is_drawn_completed_and_deleted(page, server, tmp_path):
    project = api_project(server, "E2E boxes", {"detection": ["thing"]}, make_images(tmp_path, 3))
    open_label(page, server, project)
    draw_box(page)
    page.get_by_role("button", name="Complete").click()
    page.get_by_text("1 of 3 labeled").wait_for()
    eventually(lambda: boxes(server, project) == 1 and summary(server, project, "detection")["complete"] == 1)
    draw_box(page)  # on the next image
    eventually(lambda: boxes(server, project) == 2)
    page.keyboard.press("Delete")  # the new box is the selected one
    eventually(lambda: boxes(server, project) == 1)


def test_a_polygon_is_closed_and_completed(page, server, tmp_path):
    project = api_project(server, "E2E shapes", {"segmentation": ["thing"]}, make_images(tmp_path, 3))
    open_label(page, server, project)
    box = stage(page)
    for fx, fy in ((0.2, 0.2), (0.7, 0.2), (0.7, 0.7), (0.2, 0.7)):
        page.mouse.click(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
        page.wait_for_timeout(150)
    page.keyboard.press("Enter")
    page.get_by_role("button", name="Complete").click()
    page.get_by_text("1 of 3 labeled").wait_for()
    eventually(
        lambda: (
            sum(summary(server, project, "segmentation")["boxes_per_class"].values()) == 1
            and summary(server, project, "segmentation")["complete"] == 1
        )
    )


def test_anomaly_images_are_normal_or_defect(page, server, tmp_path):
    project = api_project(server, "E2E anomaly", {"anomaly": []}, make_images(tmp_path, 4))
    open_label(page, server, project)
    page.keyboard.press("1")
    page.get_by_text("1 of 4 labeled").wait_for()
    page.keyboard.press("2")
    page.get_by_text("2 of 4 labeled").wait_for()
    counts = summary(server, project, "anomaly")["per_class"]
    assert sorted(counts.values()) == [1, 1]
