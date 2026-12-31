from tests.continuous_learning.web.page_helpers import read_static


def test_check_labels_keeps_one_bar_row_and_hides_the_review_row_but_its_button():
    css = read_static("css", "flags.css")
    # while checking the review row keeps only the pressed button: the segments and the hints do not apply
    pressed = '.review-filter:has(.label-check-open[aria-pressed="true"])'
    assert pressed + " :is(.review-row-upper, .review-row-lower) > :not(.review-end)," in css
    assert pressed + " .review-end > :not(.label-check-open) { display: none; }" in css
    # Confirm, Flag, Stop and the "?" never wrap; Flag looks pressed on a flagged image
    assert ".label-check-actions { display: flex; flex: none; flex-wrap: nowrap;" in css
    assert '.label-check-flag[aria-pressed="true"]' in css


def test_the_check_labels_button_ends_the_review_row_only_where_show_everything_fits():
    css = read_static("css", "flags.css")
    # narrower than that the button stays in the first row, in its place in the source, and never wraps
    assert "@container review (min-width: 1300px) {\n  .label-check-open { order: 2; }" in css
    assert css.count(".label-check-open { order: 2; }") == 1
