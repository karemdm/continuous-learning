from tests.continuous_learning.web.page_helpers import read_static


def test_the_chosen_grid_segment_keeps_the_weight_of_the_others():
    """A bold chosen segment changed its width when the choice moved."""
    learn = read_static("css", "label-learn.css")
    chosen = learn[learn.index('.segmented > .review-segment[aria-checked="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in chosen
    assert "box-shadow: inset 0 0 0 1px var(--brand);" in chosen
    size = read_static("css", "data.css")
    pressed = size[size.index('.size-control > button[aria-pressed="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in pressed


def test_the_reason_learn_is_disabled_keeps_learn_at_the_top_right_of_label():
    """A long reason, or none, moved Learn between the rows of the header; at 1024 px the reason was cut."""
    css = read_static("css", "label-learn.css")
    wide = css[css.index("@media (min-width: 768px) {\n  .label-head > .label-learn") :].split("\n}\n")[0]
    assert ".label-learn .learn-host { flex-wrap: nowrap; }" in wide
    # the reason takes two lines and is never cut at 1024
    assert "order: -1; flex: 0 1 16rem;" in wide and "-webkit-line-clamp: 2;" in wide
    # Learn ends the first row in every state: the goal line and the automatic learning take the second
    assert ".label-head > .label-learn { order: 1; margin-inline-start: auto; }" in wide
    assert ".label-head > :is(.label-goal, .label-auto) { order: 2; }" in wide
    assert '::after { content: ""; order: 1; flex-basis: 100%; }' in wide
    learn = read_static("js", "components", "learn-panel.js")
    assert "reason.textContent = said;" in learn
    assert "reason.title = said && (why || missing);" in learn  # whole in the tooltip


def test_clear_suggestions_stays_on_one_line_on_a_phone():
    """The button wrapped onto two lines at 375 px; the sentence beside it gives way, whole in its tooltip."""
    css = read_static("css", "label-learn.css")
    assert ".review-clear { flex: none; white-space: nowrap; }" in css
    text = css[css.index(".review-source-text {") :].split("}")[0]
    assert "-webkit-line-clamp: 2;" in text and "min-inline-size: 0;" in text
    orphans = read_static("js", "components", "review", "review-orphans.js")
    assert 'title: t("ui.review.orphaned.text")' in orphans


def test_every_not_class_button_stays_in_view_on_a_narrow_strip():
    """The third "Not ..." was cut at 1200 px; the buttons shrink and their names end in an ellipsis."""
    css = read_static("css", "label-learn.css")
    drop = css[css.index(".suggest-drop {") :].split("}")[0]
    assert "flex: 0 1 auto;" in drop and "min-inline-size: 0;" in drop
    name = css[css.index(".suggest-drop > :last-child {") :].split("}")[0]
    assert "overflow: hidden;" in name and "text-overflow: ellipsis;" in name
    paint = read_static("js", "components", "label", "label-paint.js")
    assert 'title: t("ui.review.not_class_title", { name: item.name })' in paint  # the whole name


def test_a_narrow_thumbnail_of_the_queue_gives_the_class_name_the_room_of_its_swatch():
    css = read_static("css", "label-learn.css")
    narrow = css[css.index("@container (max-width: 8rem) {") :].split("\n}\n")[0]
    assert ".queue-mark .suggest-chip .class-swatch { display: none; }" in narrow
    assert ".queue-mark .suggest-chip { padding-inline: var(--space-1); }" in narrow
    assert "suggest-level" not in narrow  # the icon of the level stays
