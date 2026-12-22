# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "curation", "curation-viewer.js")
FILTER_URL = (STATIC_DIR / "js" / "shell" / "image-filter.js").as_uri()
RETURN_URL = (STATIC_DIR / "js" / "components" / "curation" / "curation-return.js").as_uri()
PROJECT_URL = (STATIC_DIR / "js" / "shell" / "current-project.js").as_uri()

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "" };
globalThis.Image = class { decode() { return new Promise(() => {}); } };
globalThis.fetch = async () => ({
  ok: true, status: 200, json: async () => ({ tags: [] }), headers: new Headers(),
});
const images = [
  { id: "a", name: "a.png", task: 3, label: null },
  { id: "b", name: "b.png", task: null, label: null },
];
const makeGrid = (over = {}) => ({
  imageAt: (i) => images[i] ?? null,
  state: () => ({ total: images.length }),
  loadAt: () => {},
  indexOf: (id) => images.findIndex((image) => image.id === id),
  focusIndex: (i) => closed.push(i),
  ...over,
});
const closed = [];
const s = { project: { id: "p1", type: "detection" }, classes: [{ id: "c1", name: "Cat" }], check: "odd", task: null,
  limits: {}, ids: [], source: "", gallery: null };
const lightbox = () => document.querySelector("dialog.lightbox");
const find = (label) => lightbox().querySelectorAll("button").find((b) => b.textContent === label);
"""


@needs_node
def test_viewing_an_image_opens_the_lightbox_on_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.viewImage(s, makeGrid(), 1);
        await tick();
        return { open: lightbox() !== null,
                 src: lightbox().querySelector(".lightbox-img").getAttribute("src") };
        """,
    )
    assert shown["open"] is True
    assert shown["src"] == "/api/images/b/thumb"


@needs_node
def test_a_position_with_no_image_opens_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.viewImage(s, makeGrid(), 9);
        await tick();
        return { open: lightbox() !== null };
        """,
    )
    assert shown == {"open": False}


@needs_node
def test_open_in_label_asks_for_that_image_and_goes_to_the_label_screen():
    shown = dom_run(
        MODULE,
        PAGE
        + f"""
        const filter = await import("{FILTER_URL}");
        const back = await import("{RETURN_URL}");
        (await import("{PROJECT_URL}")).setCurrentProject({{ id: "p1", name: "One" }});
        mod.viewImage(s, makeGrid(), 0);
        await tick();
        find("ui.data.lightbox.open_in_label").click();
        return {{ hash: location.hash, review: filter.takeRequestedReview("p1"), kept: back.takeCurationPlace("p1") }};
        """,
    )
    assert shown["kept"]["check"] == "odd" and shown["kept"]["imageId"] == "a"  # Back finds the tab as it was
    assert shown["hash"].endswith("/p1/label")  # the whole project: the task chosen in Label stays as it is
    assert shown["review"]["imageId"] == "a"
    assert shown["review"]["includeReference"] is False


@needs_node
def test_closing_gives_the_focus_back_to_the_grid_tile_or_calls_the_given_callback():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.viewImage(s, makeGrid(), 1);
        await tick();
        find("ui.close").click();
        const others = [];
        mod.viewImage(s, makeGrid(), 0, (last) => others.push(last));
        await tick();
        find("ui.close").click();
        return { closed, others };
        """,
    )
    assert shown == {"closed": [1], "others": [0]}


@needs_node
def test_the_viewer_offers_the_flag_and_the_tags_of_the_image():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.viewImage(s, makeGrid({ loadedImages: () => images }), 0);
        await tick();
        const extra = lightbox().querySelector(".lightbox-extra");
        return { flag: extra.querySelector(".flag-row, .flag-note") !== null,
                 tags: extra.querySelector(".lightbox-tags") !== null };
        """,
    )
    assert shown == {"flag": True, "tags": True}
