from tests.continuous_learning.web.page_helpers import read_static


def test_the_image_adjustments_are_kept_per_project_and_can_go_back_to_the_original():
    script = read_static("js", "shell", "image-tune.js")
    assert "image_tune_${projectId}" in script
    assert "ORIGINAL = Object.freeze({ brightness: 100, contrast: 100, gamma: 1 })" in script
    panel = read_static("js", "components", "image-tune.js")
    # a visible Close and the way back to the original
    assert 'icon("close")' in panel and "ui.label.tune.reset" in panel and "ui.close" in panel
    assert 'event.key === "Escape"' in panel
