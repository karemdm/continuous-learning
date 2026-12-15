from tests.continuous_learning.web.page_helpers import read_static


def test_the_errors_toggle_has_a_name_and_a_count_in_the_plural():
    # issue #630: an unlabeled eye icon, and "1 of 1 boxes"
    layer = read_static("js", "components", "box-error-layer.js")
    assert 'icon("warning")' in layer and 'button.title = words("ui.labelerrors.hint"' in layer
    assert "count: tally.total" in read_static("js", "components", "box-threshold.js")
