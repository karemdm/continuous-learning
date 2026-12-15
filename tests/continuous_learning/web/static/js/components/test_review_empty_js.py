from tests.continuous_learning.web.page_helpers import read_static


def test_an_empty_review_offers_the_images_left_to_label_before_the_ones_kept_to_measure():
    """Issue #1219: Include images kept to measure is the button only when no image waits to be labeled."""
    words = read_static("js", "components", "review-empty.js")
    held = words.index("ui.review.empty.held")
    assert "(review?.to_label ?? 0) === 0" in words[held - 200 : held]
