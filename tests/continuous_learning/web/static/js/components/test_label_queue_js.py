from tests.continuous_learning.web.page_helpers import read_component, read_static


def test_the_queue_can_be_scoped_by_extra_query_parameters():
    script = read_static("js", "components", "label-queue.js")
    assert "setScope" in script and "[value].flat().map((one) => [key, one])" in script


def test_changing_image_keeps_a_polygon_being_drawn():
    queue = read_component("label-queue.js")
    assert queue.count("s.canLeave()") == 4
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert 'showToast(t("ui.shapes.draft_open")' in nav
    assert "canLeave: () => canLeave(s)" in read_static("js", "components", "boxes", "box-build.js")
