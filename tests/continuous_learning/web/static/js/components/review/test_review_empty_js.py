# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_an_empty_review_offers_the_images_left_to_label_before_the_ones_kept_to_measure():
    """Include images kept to measure is the button only when no image waits to be labeled."""
    expression = (
        "[{to_review: 0, held_back: 4, to_label: 0}, {to_review: 0, held_back: 4, to_label: 2}].map((review) =>"
        " emptyList({kind: 'review', hasModel: true, level: null, includeHeld: false, review, waiting: 0}))"
    )
    held, to_label = node_json(("components", "review", "review-empty.js"), "emptyList", expression)
    assert held["label"] == "ui.review.empty.include" and held["next"] == {"includeReference": True}
    assert to_label["label"] == "ui.review.empty.show_to_label"
    assert to_label["next"] == {"segment": "to_label", "level": None}


@needs_node
def test_an_empty_to_label_list_points_to_the_suggestions_waiting_for_review():
    expression = (
        "[{to_review: 26}, {to_review: 0}].map((review) =>"
        " emptyList({kind: 'to_label', hasModel: true, level: null, includeHeld: false, review, waiting: 0}))"
    )
    waiting, none = node_json(("components", "review", "review-empty.js"), "emptyList", expression)
    assert waiting["label"] == "ui.review.empty.show_review"
    assert waiting["next"] == {"segment": "review", "level": None}
    assert none["label"] == "ui.label.empty.show_labeled"


@needs_node
def test_an_empty_review_offers_to_suggest_when_the_current_version_has_not_seen_the_waiting_images():
    expression = (
        "[{model: 1}, null].map((unseen) =>"
        " emptyList({kind: 'review', hasModel: true, level: null, includeHeld: false, review: {to_review: 0, to_label: 39}, waiting: 39, unseen}))"
    )
    unseen, seen = node_json(("components", "review", "review-empty.js"), "emptyList", expression)
    assert unseen["next"] == {"suggest": True} and unseen["label"] == "ui.next.suggest.action"
    assert seen["label"] == "ui.review.empty.show_to_label"
