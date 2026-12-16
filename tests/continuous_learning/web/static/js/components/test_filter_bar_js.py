from tests.continuous_learning.web.page_helpers import read_box_screen, read_data_page, read_static


def test_the_filters_of_a_type_of_boxes_are_the_four_states():
    bar = read_static("js", "components", "filter-bar.js")
    assert 'STATES = ["in_progress", "complete", "no_object"]' in bar and "MARKS" not in bar
    review = read_static("js", "components", "review-filter.js")
    assert 'STATUS_CHIPS = ["in_progress", "complete", "no_object"]' in review
    assert "boxes: BOX_TYPES.has(project.type)" in read_data_page()
    screen = read_box_screen()
    assert "createReviewFilter({" in screen and "boxes: true," in screen
    summary = read_static("js", "components", "project-summary.js")
    assert 't("ui.next.stat.complete")' in summary


def test_the_kept_to_measure_chip_has_a_count_and_goes_away_at_zero():
    """The chip of Data carries the number and the sentence shows while it is on."""
    bar = read_static("js", "components", "filter-bar.js")
    assert 'referenceCount !== 0 || filter.kind === "reference"' in bar and "setReferenceCount(count)" in bar
    reference = read_static("js", "components", "reference-bar.js")
    assert "const quiet = data.total + data.seen > 0 && !active;" in reference
    assert "note.hidden = quiet && reserve.hidden;" in reference


def test_keep_some_to_measure_never_stands_alone_without_a_sentence():
    reference = read_static("js", "components", "reference-bar.js")
    assert (
        't("ui.reference.kept_short", { count: data.total, images: formatNumber(data.total) })' in reference
    )


def test_both_label_screens_draw_the_tag_filter_after_the_class_filter_and_the_tags_in_info():
    bar = read_static("js", "components", "filter-bar.js")
    assert "s.classFilter.element, ...(s.after ? [s.after] : []), ...levelChips(s));" in bar
    for screen in (("label", "label-init.js"), ("boxes", "box-build.js")):
        code = read_static("js", "components", *screen)
        assert "after: queueTagFilter(s, s.queueScope)," in code
        assert "tags: labelTagSection(s), flag: s.flag, notes: s.notes });" in code
    for paint in (("label", "label-paint.js"), ("boxes", "box-strip.js")):
        assert "    image,\n" in read_static("js", "components", *paint).replace("\r\n", "\n")
    info = read_static("js", "components", "label-info.js")
    assert "s.list, flag?.element ?? null, tags?.element ?? null, s.rejectedBlock" in info
    assert "if (s.tags && image?.id !== s.tagged) {" in info
    queue = read_static("js", "components", "label-queue.js")
    assert "[value].flat().map((one) => [key, one])" in queue
    assert ".label-tags[hidden] { display: none; }" in read_static("css", "tags.css")
