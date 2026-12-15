from tests.continuous_learning.web.page_helpers import read_static


def test_a_learning_with_nothing_new_asks_before_learning_again_on_purpose():
    again = read_static("js", "components", "learn-again.js")
    assert "ui.learn.same.title" in again and "ui.learn.same.confirm" in again
    assert "resolve(true)" in again and "resolve(false)" in again  # closing the dialog learns nothing
    panel = read_static("js", "components", "learn-panel.js")
    assert '"nothing_new"' in panel and "askLearnAgain(error.params)" in panel
    assert "consent, again }" in panel  # the body says when the person chose to learn again
