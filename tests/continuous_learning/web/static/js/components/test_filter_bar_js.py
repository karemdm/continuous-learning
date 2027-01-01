# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import (
    STATIC_DIR,
    needs_node,
    read_box_screen,
    read_data_page,
    read_static,
)

MODULE = ("components", "filter-bar.js")
REVIEW_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "review", "review-filter.js").as_uri())
REFERENCE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "reference-bar.js").as_uri())

BAR = """
const bar = (options) => mod.createFilterBar({ projectId: "p1", classes: [], onChange() {}, ...options });
const kinds = (made) => made.element.querySelectorAll("[data-filter]").map((button) => [button.dataset.filter, button.textContent]);
"""


@needs_node
def test_the_filters_of_a_type_of_boxes_are_the_four_states():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const select = bar({ states: true, compact: true }).element.querySelector(".show-select");
        const valueOf = (option) => option.value || option.getAttribute("value");
        const reviews = await import("""
        + REVIEW_URL
        + """);
        const review = reviews.createReviewFilter({ onChange() {}, boxes: true });
        review.set({ segment: "labeled" });
        return {
          shown: select.children.map(valueOf).filter((value) => value.startsWith("status-")),
          marks: select.children.filter((option) => valueOf(option).includes("mark")).length,
          chips: review.element.querySelectorAll("[data-status]").map((chip) => chip.dataset.status),
        };
        """,
    )
    assert shown["shown"] == ["status-in_progress", "status-complete", "status-no_object"]
    assert shown["marks"] == 0
    assert shown["chips"] == ["all", "complete", "no_object"]  # in progress is not under Labeled


def test_the_data_page_and_the_box_screen_ask_for_the_states_of_boxes():
    assert "boxes: BOX_TYPES.has(project.type)" in read_data_page()
    screen = read_box_screen()
    assert "createReviewFilter({" in screen and "boxes: true," in screen
    summary = read_static("js", "components", "project-summary.js")
    assert 't("ui.next.stat.complete")' in summary


@needs_node
def test_the_kept_to_measure_chip_has_a_count_and_goes_away_at_zero():
    """The chip of Data carries the number and the sentence shows while it is on."""
    shown = dom_run(
        MODULE,
        BAR
        + """
        const made = bar({ reference: true });
        const unknown = kinds(made).at(-1);
        made.setReferenceCount(5);
        const five = kinds(made).at(-1);
        made.element.querySelector('[data-filter="reference"]').click();
        made.setReferenceCount(0);
        const chosen = kinds(made).at(-1)[0];  // the chip stays while it is the filter
        const other = bar({ reference: true });
        other.setReferenceCount(0);
        return { unknown, five, chosen, zero: kinds(other).map(([kind]) => kind).includes("reference") };
        """,
    )
    assert shown["unknown"] == ["reference", "ui.data.filter.reference"]
    assert shown["five"] == ["reference", "ui.data.filter.reference_count"]
    assert shown["chosen"] == "reference" and shown["zero"] is False


@needs_node
def test_keep_some_to_measure_never_stands_alone_without_a_sentence():
    shown = dom_run(
        MODULE,
        """
        let labeled = 10;
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ labeled, reference: { total: 3, seen: 0, paired: 0, agree: 0 } }) });
        const references = await import("""
        + REFERENCE_URL
        + """);
        const line = references.createReferenceBar({ projectId: "p1", type: "classification", show: false, onToggle() {}, onReserve() {} });
        const note = () => [line.element.querySelector(".reference-note").hidden, line.element.querySelector(".reference-note").textContent];
        await line.reload();
        const quiet = note();
        line.setActive(true);
        const active = note();
        labeled = 0;
        document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
        line.setActive(false);
        await line.reload();
        return { quiet, active, alone: note()[0] };
        """,
    )
    assert shown["quiet"] == [False, "ui.reference.kept_short"]
    assert shown["active"] == [False, "ui.reference.total"]
    assert shown["alone"] is True  # no Keep button: the chip answers for them


@needs_node
def test_the_tag_filter_comes_after_the_class_filter_and_before_the_levels():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const after = document.createElement("div");
        after.className = "tag-filter";
        const made = bar({ after, levels: true });
        return made.element.children.map((child) => child.className.split(" ")[0]);
        """,
    )
    assert shown[0] == "segmented" and shown.index("tag-filter") == 2
    assert shown[3:] == ["chip-group-label", "segmented"]


def test_both_label_screens_draw_the_tag_filter_and_the_tags_in_info():
    for screen in (("label", "label-init.js"), ("boxes", "box-build.js")):
        code = read_static("js", "components", *screen)
        assert "after: queueTagFilter(s, s.queueScope)," in code
        assert "tags: labelTagSection(s), flag: s.flag, notes: s.notes });" in code
    for paint in (("label", "label-paint.js"), ("boxes", "box-strip.js")):
        assert "    image,\n" in read_static("js", "components", *paint).replace("\r\n", "\n")
    info = read_static("js", "components", "label", "label-info.js")
    assert "s.list, flag?.element ?? null, tags?.element ?? null, s.rejectedBlock" in info
    assert "if (s.tags && image?.id !== s.tagged) {" in info
    queue = read_static("js", "components", "label", "label-queue.js")
    assert "[value].flat().map((one) => [key, one])" in queue
    assert ".label-tags[hidden] { display: none; }" in read_static("css", "tags.css")
