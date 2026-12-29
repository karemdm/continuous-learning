# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_data_page, read_static

MODULE = ("components", "image-grid.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
ENGLISH = json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))

SETUP = """
globalThis.getComputedStyle = () => ({ gridTemplateColumns: "100px 100px 100px 100px", rowGap: "0", overflowY: "auto" });
window.addEventListener = () => {};
Element.prototype.scrollBy = () => {};
let total = 1000;
let english = "";
const asked = [];
globalThis.fetch = async (url) => {
  if (String(url).startsWith("/api/i18n/")) {
    const words = JSON.parse((await import("node:fs")).readFileSync(english, "utf-8"));
    return { ok: true, status: 200, json: async () => words, headers: new Headers() };
  }
  asked.push(decodeURIComponent(String(url)));
  const offset = Number(new URL(String(url), "http://x").searchParams.get("offset"));
  const items = Array.from({ length: Math.min(120, total - offset) }, (_, at) => ({ id: `i${offset + at}`, name: `n${offset + at}`, width: 10, height: 10, boxes: 2, complete: true, status: "done", added: `2026-12-0${(offset + at) % 2 ? 2 : 1}T00:00:00+00:00` }));
  return { ok: true, status: 200, json: async () => ({ items, total }), headers: new Headers() };
};
const heard = [];
const hear = document.addEventListener.bind(document);
document.addEventListener = (type, fn, options) => { heard.push([type, options?.capture ?? false, options?.passive ?? false, Boolean(options?.signal)]); hear(type, fn, options); };
const scroller = document.createElement("div");
document.body.append(scroller);
const make = (type) => {
  const grid = mod.createImageGrid({ projectId: "p1", scope: { type }, signal: new AbortController().signal, onChange() {}, onOpen() {} });
  scroller.append(grid.element);
  return grid;
};
"""


@needs_node
def test_the_grid_of_a_segmentation_project_speaks_of_shapes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        english = """
        + ENGLISH
        + """;
        await (await import("""
        + I18N_URL
        + """)).setLanguage("en", false);
        const said = async (type) => {
          const grid = make(type);
          await grid.reload();
          return grid.element.querySelector(".thumb-marks").title;
        };
        return [await said("segmentation"), await said("detection")];
        """,
    )
    shapes, boxes = shown
    assert "2 shapes" in shapes and "2 boxes" in boxes


def test_the_data_page_and_the_viewer_draw_the_shapes_of_a_segmentation_project():
    library = read_data_page()
    # one class for a whole image does not apply to boxes or regions: they are labelled in Label
    assert 'q("#selection-label").hidden = selected === 0 || isObjectType(s.project.type);' in library
    assert "marks: createLabelOverlay({ projectId: project.id, type: project.type," in library
    lightbox = read_static("js", "components", "lightbox.js")
    assert (
        "marks?.show(image);" in lightbox and "new ResizeObserver(() => fitMarks(marks, picture))" in lightbox
    )
    overlay = read_static("js", "components", "label", "label-overlay.js")
    assert "`${suggested ? guesses : path}/masks/${encodeURIComponent(shape.id)}.png`" in overlay
    assert 'fill("evenodd")' in read_static("js", "components", "shapes", "shape-overlay.js")
    assert ".lightbox-marks { position: relative; pointer-events: none; }" in read_static("css", "data.css")


@needs_node
def test_the_grid_jumps_to_a_position_and_hears_the_scroll_of_the_page_or_of_a_dialog():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const grid = make("classification");
        await grid.reload();
        const jump = grid.element.querySelector(".grid-jump");
        const long = jump.hidden;
        jump.querySelector("input").value = "5000";  // past the end: the last image
        jump.dispatchEvent(new Event("submit", { cancelable: true }));
        await tick();
        await tick();
        const offsets = asked.map((url) => new URL(url, "http://x").searchParams.get("offset"));
        total = 5;
        const short = make("classification");
        await short.reload();
        return { long, short: short.element.querySelector(".grid-jump").hidden, offsets, active: grid.activeIndex(), heard: heard.filter(([type]) => type === "scroll") };
        """,
    )
    assert shown["long"] is False and shown["short"] is True  # a short list needs no jump
    assert shown["offsets"][:2] == ["0", "960"] and shown["active"] == 999
    # the page or a dialog body scrolls: heard in the capture phase, passive, until the page is left
    assert shown["heard"][0] == ["scroll", True, True, True]


@needs_node
def test_the_images_added_since_an_import_are_marked_new_in_any_order():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const grid = make("classification");
        await grid.reload();
        grid.markNew("2026-12-02T00:00:00+00:00", true);  // the odd positions were added by the import
        const marked = () => [...grid.element.querySelectorAll(".is-new")].map((cell) => Number(cell.dataset.index));
        const first = marked();
        const focused = grid.activeIndex();
        await grid.reload();
        return { first, focused, after: marked() };
        """,
    )
    assert shown["first"] and all(index % 2 == 1 for index in shown["first"])
    assert shown["focused"] == 1  # the first new image read
    assert shown["after"] == []  # a reload forgets the import


@needs_node
def test_a_server_that_cannot_be_reached_is_named_and_try_again_loads_the_broken_thumbnails_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        english = """
        + ENGLISH
        + """;
        await (await import("""
        + I18N_URL
        + """)).setLanguage("en", false);
        const grid = make("detection");
        await grid.reload();
        const answer = globalThis.fetch;
        globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
        await grid.reload();
        const said = grid.element.querySelector(".grid-foot").textContent;
        globalThis.fetch = answer;
        await grid.reload();
        grid.element.querySelector(".thumb").classList.add("is-broken");
        grid.element.querySelector(".grid-foot button").click();
        return { said, broken: grid.element.querySelectorAll(".thumb.is-broken").length };
        """,
    )
    assert shown["said"].startswith("Could not reach the app.")
    assert shown["broken"] == 0


@needs_node
def test_a_tab_that_becomes_visible_loads_again_the_thumbnails_that_did_not_load():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const grid = make("classification");
        await grid.reload();
        const [failed, loaded] = grid.element.querySelectorAll(".thumb-img");
        Object.assign(failed, { complete: true, naturalWidth: 0 });
        Object.assign(loaded, { complete: true, naturalWidth: 100 });
        failed.closest(".thumb").classList.add("is-broken");
        loaded.setAttribute("src", "/kept");
        failed.setAttribute("src", "/again");
        Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
        document.dispatchEvent(new Event("visibilitychange"));
        return { broken: failed.closest(".thumb").classList.contains("is-broken"), kept: loaded.getAttribute("src"),
          heard: heard.some(([type, , , signal]) => type === "visibilitychange" && signal) };
        """,
    )
    assert shown == {"broken": False, "kept": "/kept", "heard": True}
