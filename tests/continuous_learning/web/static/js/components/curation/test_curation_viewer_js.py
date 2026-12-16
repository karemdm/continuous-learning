from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "curation", "curation-viewer.js")
FILTER_URL = (STATIC_DIR / "js" / "shell" / "image-filter.js").as_uri()
PROJECT_URL = (STATIC_DIR / "js" / "shell" / "current-project.js").as_uri()

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "" };
globalThis.Image = class { addEventListener() {} };
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({}), headers: new Headers() });
const images = [
  { id: "a", name: "a.png", task: 3, label: null },
  { id: "b", name: "b.png", task: null, label: null },
];
const makeGrid = (over = {}) => ({
  imageAt: (i) => images[i] ?? null,
  state: () => ({ total: images.length }),
  loadAt: () => {},
  focusIndex: (i) => closed.push(i),
  ...over,
});
const closed = [];
const s = { project: { id: "p1", type: "detection" }, classes: [{ id: "c1", name: "Cat" }] };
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
        (await import("{PROJECT_URL}")).setCurrentProject({{ id: "p1", name: "One" }});
        mod.viewImage(s, makeGrid(), 0);
        await tick();
        find("ui.data.lightbox.open_in_label").click();
        return {{ hash: location.hash, review: filter.takeRequestedReview("p1") }};
        """,
    )
    assert "p1" in shown["hash"]
    assert "label" in shown["hash"]
    assert shown["hash"].endswith("3") or "task=3" in shown["hash"] or "/3" in shown["hash"]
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
