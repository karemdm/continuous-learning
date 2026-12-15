import json

from tests.continuous_learning.web.page_helpers import read_box_screen, read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_buttons_of_accept_in_batch_look_off_and_say_why_in_view():
    box = read_static("js", "components", "box-threshold.js")
    css = read_label_css()
    assert 'class: "threshold-why muted"' in box and 'aria-describedby", s.why.id' in box
    assert ".threshold-foot .btn:disabled { opacity: 0.55;" in css


def test_the_hint_of_the_missing_images_is_an_estimate_and_says_when_the_project_has_too_few():
    threshold = read_static("js", "components", "box-threshold.js")
    assert "more > left" in threshold and "ui.boxreview.likely.beyond" in threshold
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "ui.boxreview.likely.beyond" in words
        assert "pelo menos" not in words["ui.boxreview.likely.more.other"]
        assert "at least" not in words["ui.boxreview.likely.more.other"]


def test_the_bar_of_the_threshold_keeps_its_place_when_the_last_suggestion_is_answered():
    # issue #683: the bar went away and the image grew into its room, so the image moved
    bar = read_static("js", "components", "box-threshold.js")
    screen = read_box_screen()
    css = read_label_css()
    assert "reserve: (on) => reserve(s, on)" in bar
    assert "ui.boxreview.threshold.answered" in bar and "is-answered" in bar
    assert "s.threshold.reserve(s.answeredFor !== null)" in screen
    assert ".box-threshold.is-answered { min-block-size: 66px; }" in css
