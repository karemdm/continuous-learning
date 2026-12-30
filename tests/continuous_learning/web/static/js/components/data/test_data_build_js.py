from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import DATA_PAGE, needs_node, read_static

from continuous_learning.core.errors import texts


def test_the_search_by_text_is_a_filter_of_images_and_a_selection_of_curation(client):
    # one field in the Images toolbar (with the file name search) and one box in the head of Curation
    page = client.get("/").text
    assert '<div id="data-search"></div>' in page and '<div id="data-text-status"></div>' in page
    assert '<div id="data-text-search"></div>' not in page
    build = read_static("js", "components", "data", "data-build.js")
    assert (
        "onResults: (ids, query) => setIds(s, ids, query)," in build
        and "onClear: () => setIds(s, [])," in build
    )
    chip = read_static("js", "components", "ids-chip.js")
    assert 'export const TEXT_KEY = "text";' in chip and 't("ui.text_search.chip", { count, query })' in chip
    curation = read_static("js", "components", "curation", "curation.js")
    assert "createCurationSearch(s, (ids, source) => select(s, ids, source))" in curation
    assert "leaveSearch(s, source);" in curation
    search = read_static("js", "components", "text-search.js")
    assert 'event.key === "Enter"' in search and 'event.key === "Escape"' in search
    assert 'error.code === "weights_consent_required" && !consent' in search
    assert '"ui.text_search.consent_accept"' in search and "/api/jobs/${current.id}" in search
    assert "createImageGrid" not in search and "selection-bar" not in search
    css = read_static("css", "data.css")
    assert ".text-search .input, .text-search .btn { min-block-size: var(--control-row);" in css
    assert ".text-search .btn, .text-search .input { min-block-size: var(--hit-min); }" in css
    for lang in ("pt", "en"):
        words = texts(lang)
        assert "{name}" in words["ui.text_search.note"] and "{query}" in words["ui.text_search.source"]


@needs_node
def test_only_classes_have_the_learn_button_in_data():
    # for boxes, polygons and masks the button only opened Models > Train, which Label and Overview offer
    shown = dom_run(
        ("components", "data-library.js"),
        page_script()
        + DATA_PAGE
        + """
        const classes = await mountData();
        const boxes = await mountData({ type: "detection", typeList: [{ id: "detection" }] });
        const learn = (root) => root.querySelector("#data-learn").children.length;
        return [learn(classes), learn(boxes)];
        """,
    )
    assert shown == [1, 0]


@needs_node
def test_the_learn_panel_of_data_tells_its_review_filter_that_a_learning_is_paused():
    shown = dom_run(
        ("components", "data-library.js"),
        page_script()
        + DATA_PAGE
        + """
        const paused = { id: "l1", kind: "learn_and_suggest", state: "cancelled", resumable: true,
          params: { type: "classification" } };
        const root = await mountData({}, "", {
          "/api/families*": { families: [{ id: "f1", functionality: "classification" }] },
          "/api/jobs*": { jobs: [paused] },
          "/api/projects/p0001/types/classification/models": {
            models: [], current: null, state: { can_learn: true },
          },
        });
        await tick();
        await tick();
        return [...root.querySelectorAll(".review-learn-first")].map((note) => note.textContent.trim());
        """,
    )
    assert shown == ["ui.review.learn_paused"]
