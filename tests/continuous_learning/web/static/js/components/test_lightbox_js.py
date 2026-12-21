# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_data_page

MODULE = ("components", "lightbox.js")

VIEWER = """
globalThis.Image = class { addEventListener() {} };
const images = [0, 1, 2].map((n) => ({ id: `i${n}`, name: `img${n}.jpg`, width: 640, height: 480 }));
const shown = [];
const extra = { element: document.createElement("div"), show: (image) => shown.push(image.id) };
extra.element.append(document.createElement("input"));
mod.openLightbox({ index: 0, imageAt: (n) => images[n] ?? null, total: () => images.length, loadMore: async () => {},
  onClose() {}, extra, describe: (image) => `about ${image.id}` });
const dialog = document.querySelector("dialog");
const key = (target, name) => target.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name }));
"""


@needs_node
def test_the_image_viewer_is_a_named_modal_dialog_that_says_what_the_image_is():
    seen = dom_run(
        MODULE,
        VIEWER
        + """
        const named = ["role", "aria-modal", "aria-labelledby", "aria-describedby"].map((name) => dialog.getAttribute(name));
        return { named, title: dialog.querySelector("#lightbox-title").textContent,
          meta: dialog.querySelector("#lightbox-meta").textContent, open: dialog.open };
        """,
    )
    assert seen["named"] == ["dialog", "true", "lightbox-title", "lightbox-meta"]
    assert seen["title"] == "img0.jpg" and seen["open"] is True
    assert seen["meta"].endswith("about i0")
    assert "describe: (image) => describeImage(image," in read_data_page()


@needs_node
def test_the_viewer_keeps_the_arrow_keys_for_its_text_boxes():
    seen = dom_run(
        MODULE,
        VIEWER
        + """
        key(extra.element.querySelector("input"), "ArrowRight");
        await tick();
        const inBox = dialog.querySelector("#lightbox-title").textContent;
        key(dialog, "ArrowRight");
        await tick();
        return { inBox, moved: dialog.querySelector("#lightbox-title").textContent, shown,
          inside: dialog.contains(extra.element) };
        """,
    )
    assert seen["inBox"] == "img0.jpg" and seen["moved"] == "img1.jpg"
    assert seen["shown"] == ["i0", "i1"] and seen["inside"] is True


@needs_node
def test_the_picture_takes_its_final_size_before_the_original_loads_and_never_grows_past_its_own():
    seen = dom_run(
        MODULE,
        """
        globalThis.Image = class { addEventListener() {} };
        const images = [{ id: "a", name: "big.jpg", width: 5000, height: 2500 },
          { id: "b", name: "small.jpg", width: 80, height: 40 }, { id: "c", name: "none.jpg" }];
        mod.openLightbox({ index: 0, imageAt: (n) => images[n] ?? null, total: () => images.length,
          loadMore: async () => {}, onClose() {} });
        const dialog = document.querySelector("dialog");
        const picture = dialog.querySelector(".lightbox-img");
        const sizes = () => [picture.style.inlineSize ?? "", picture.style.blockSize ?? ""];
        const key = (name) => dialog.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name }));
        const shown = [sizes()];
        key("ArrowRight");
        await tick();
        shown.push(sizes());
        key("ArrowRight");
        await tick();
        shown.push(sizes());
        return { shown, src: picture.getAttribute("src") };
        """,
    )
    assert seen["shown"] == [["100px", "50px"], ["80px", "40px"], ["", ""]]
    assert seen["src"].endswith(
        "/thumb"
    )  # the original has not loaded: the thumbnail already has its final size
