import json
import re

from tests.continuous_learning.web.page_helpers import read_label_css, read_label_screen, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR


def test_the_queue_toolbar_has_two_rows_and_the_model_line_is_a_tooltip():
    source = read_static("js", "components", "review-filter.js")
    assert 'el("div", { class: "review-row review-row-lower" }, s.levels, s.statuses)' in source
    assert (
        "s.segments, s.orderBox, s.includeRow, s.everything" in source
    )  # the held toggle sits in the order row
    # only "Updated by m4" and the notice of a deleted version are drawn
    assert 's.source.classList.toggle("is-quiet", newer === null && !orphaned)' in source
    assert ': model === null ? "" : t("ui.review.source", { model })' in source
    css = read_label_css()
    assert ".review-row-lower:not(:has(> :not([hidden]))) { display: none; }" in css  # no empty second row
    phone = css[css.index("/* row 1: the three segments; row 2:") :]
    assert (
        "grid-template-columns: minmax(0, 56%) minmax(0, 1fr)" in phone
        and ".review-row-upper { display: contents; }" in phone
    )


def test_the_order_menu_and_the_reasons_are_words_never_numbers():
    script = read_static("js", "components", "review-filter.js")
    assert "ordering" in script and "ui.review.order.help_useful" in script and "setOrderReady" in script
    queue = read_static("js", "components", "label-queue.js")
    assert "ui.review.reason." in queue and "data.order" in queue
    screen = read_label_screen()
    assert "ordering: true" in screen and "label_order" in screen
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("unsure", "looks_new", "variety"):
            assert not re.search(r"[0-9%]", words[f"ui.review.reason.{key}"])
        for key in ("help_to_label", "help_review", "help_useful"):
            assert not re.search(r"[0-9%]", words[f"ui.review.order.{key}"])
        assert "ui.review.order.help" not in words and words["ui.review.order.info"]


def test_the_segment_that_is_off_stays_focusable_and_says_why_in_view():
    """Without a model the segment is aria-disabled, with a visible reason and a link to Learn (#381)."""
    review = read_static("js", "components", "review-filter.js")
    assert (
        '"aria-disabled": disabled ? "true" : null' in review and "learnNote.hidden = canReview(s)" in review
    )
    assert "disabled," not in review.split("function segmentButton")[1].split("function levelChip")[0]
    assert "paintLegend(s);" in read_label_screen()


def test_suggestions_without_a_version_turn_the_review_segment_on_and_hide_the_learn_hint():
    """Suggestions of a deleted version still count as suggestions to review (#1282)."""
    review = read_static("js", "components", "review-filter.js")
    helper = review.split("function canReview(s)")[1].split("}")[0]
    assert '"to_review"' in helper and '"held_back"' in helper and "s.hasModel" in helper
    assert 'segment === "review" && !canReview(s)' in review
    assert "Learn" not in texts("pt")["ui.review.empty.go_learn"]


def test_show_everything_and_the_segment_pressed_again_show_every_image():
    # issue #1364: pressed while on, Show everything went back to the segment instead of showing every image
    source = read_static("js", "components", "review-filter.js")
    assert "onclick: () => s.onEverything() })" in source and "beforeEverything" not in source
    assert "onclick: () => pickSegment(s, segment, chosen, disabled)," in source
    pick = source[source.index("function pickSegment(") : source.index("function levelChip(")]
    assert "if (chosen && s.onEverything) {" in pick and "s.onEverything();" in pick
    review = read_static("js", "components", "data", "data-review.js")
    start = review.index("export function onEverything(s)")
    everything = review[start : review.index("export function openInLabel")]
    for cleared in ("s.filter = ALL;", "s.tags = NO_TAGS;", "s.ids = [];", "s.imageSearch.clear();"):
        assert cleared in everything and "showFilter(s);" in everything
    shown = review[review.index("function showFilter(s)") : review.index("export function applyReview(")]
    assert "keepSegmentInRoute(s.filter);" in shown
    state = read_static("js", "components", "data", "data-state.js")
    assert "segmentFromRoute(window.location.hash)" in state and "keepSegmentInRoute(filter, false);" in state
    css = read_label_css()
    assert '.review-everything[aria-pressed="true"] { background: var(--brand-soft)' in css


def test_the_labeled_tab_of_an_image_type_does_not_speak_of_boxes():
    # issue #1172: classification and anomaly have no boxes, so the tooltip of Labeled has its own words
    filter_source = read_static("js", "components", "review-filter.js")
    assert (
        's.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image"' in filter_source
    )
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        hint = texts["ui.review.segment_hint.labeled_image"]
        assert "box" not in hint.lower() and "caixa" not in hint.lower() and "shape" not in hint.lower()
