# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_data_page

MODULE = ("components", "lightbox.js")

VIEWER = """
globalThis.Image = class { decode() { return new Promise(() => {}); } };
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
def test_the_viewer_reads_the_image_again_and_shows_a_label_saved_elsewhere():
    seen = dom_run(
        MODULE,
        """
        globalThis.Image = class { decode() { return new Promise(() => {}); } };
        const images = [{ id: "i0", name: "img0.jpg", width: 5120, height: 5120, suggestion: { class_id: "c1" } }];
        const drawn = [];
        const marks = { element: document.createElement("div"), show: (image) => drawn.push(image.label?.class_id ?? null) };
        mod.openLightbox({ index: 0, imageAt: (n) => images[n] ?? null, total: () => 1, loadMore: async () => {},
          onClose() {}, marks, describe: (image) => (image.label ? "labelled" : "suggested"),
          readAgain: async () => ({ ...images[0], suggestion: null, label: { class_id: "c1" } }) });
        await tick();
        return { meta: document.querySelector("#lightbox-meta").textContent, drawn };
        """,
    )
    assert seen["meta"].endswith("labelled")
    assert seen["drawn"] == [None, "c1"]
    assert "readAgain: grid.readAgain," in read_data_page()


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
def test_a_change_of_screen_closes_the_viewer_and_stops_listening():
    seen = dom_run(
        MODULE,
        """
        const listeners = [];
        window.addEventListener = (type, fn, options) => listeners.push({ type, fn, options });
        """
        + VIEWER
        + """
        const change = listeners.find((item) => item.type === "hashchange");
        change.fn();
        return { open: dialog.open, inBody: document.body.contains(dialog), stopped: change.options.signal.aborted };
        """,
    )
    assert seen == {"open": False, "inBody": False, "stopped": True}


@needs_node
def test_closing_the_viewer_stops_watching_the_size_of_the_picture_and_of_its_marks():
    seen = dom_run(
        MODULE,
        """
        const watchers = [];
        globalThis.ResizeObserver = class {
          constructor() { this.watched = 0; watchers.push(this); }
          observe() { this.watched += 1; }
          disconnect() { this.watched = 0; }
        };
        globalThis.Image = class { decode() { return new Promise(() => {}); } };
        const image = { id: "i0", name: "img0.jpg", width: 640, height: 480 };
        const marks = { element: document.createElement("div"), control: null, show() {} };
        mod.openLightbox({ index: 0, imageAt: () => image, total: () => 1, loadMore: async () => {}, onClose() {}, marks });
        const open = watchers.map((watcher) => watcher.watched);
        [...document.querySelectorAll("dialog button")].find((button) => button.textContent === "ui.close").click();
        return { open, closed: watchers.map((watcher) => watcher.watched) };
        """,
    )
    assert seen == {"open": [1, 1], "closed": [0, 0]}


@needs_node
def test_the_picture_takes_its_final_size_before_the_original_loads_and_a_small_one_is_enlarged_only_so_far():
    seen = dom_run(
        MODULE,
        """
        globalThis.Image = class { decode() { return new Promise(() => {}); } };
        const images = [{ id: "a", name: "big.jpg", width: 5000, height: 2500 },
          { id: "b", name: "small.jpg", width: 20, height: 10 }, { id: "c", name: "none.jpg" }];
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


@needs_node
def test_the_original_replaces_the_thumbnail_only_once_it_is_decoded_and_only_for_its_own_image():
    seen = dom_run(
        MODULE,
        """
        const created = [];
        globalThis.Image = class {
          constructor() {
            this.ready = new Promise((done) => { this.done = done; });
            created.push(this);
          }
          decode() { return this.ready; }
        };
        const images = [{ id: "a", name: "a.jpg", width: 9000, height: 6000 }, { id: "b", name: "b.jpg", width: 9000, height: 6000 }];
        mod.openLightbox({ index: 0, imageAt: (n) => images[n] ?? null, total: () => images.length, loadMore: async () => {}, onClose() {} });
        const dialog = document.querySelector("dialog");
        const picture = dialog.querySelector(".lightbox-img");
        const before = [picture.getAttribute("src"), picture.classList.contains("is-loading")];
        dialog.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: "ArrowRight" }));
        await tick();
        created[0].done();
        await tick();
        const stale = picture.getAttribute("src");
        created[1].done();
        await tick();
        return { before, stale, after: picture.getAttribute("src"), loading: picture.classList.contains("is-loading") };
        """,
    )
    assert seen["before"] == ["/api/images/a/thumb", True]
    assert seen["stale"] == "/api/images/b/thumb"  # the first original came after the second image was shown
    assert seen["after"] == "/api/images/b/screen" and seen["loading"] is False


@needs_node
def test_a_picture_whose_file_the_app_lacks_says_how_to_bring_it_back():
    seen = dom_run(
        MODULE,
        """
        globalThis.Image = class { decode() { return Promise.reject(new Error("no picture")); } };
        mockApi({ "/api/images/i0/screen": { status: 409, json: { code: "image_file_missing", params: {}, detail: "not in the app" } },
          "/api/images/i1/screen": { status: 500, json: { code: "unknown", params: {} } } });
        const images = [0, 1].map((n) => ({ id: `i${n}`, name: `img${n}.jpg`, width: 64, height: 48 }));
        mod.openLightbox({ index: 0, imageAt: (n) => images[n] ?? null, total: () => 2, loadMore: async () => {}, onClose() {} });
        const dialog = document.querySelector("dialog");
        const note = () => dialog.querySelector(".lightbox-text [role=status]");
        for (let i = 0; i < 5; i += 1) await tick();
        const missing = { hidden: note().hidden, text: note().textContent };
        dialog.querySelectorAll(".lightbox-nav")[1].click();
        for (let i = 0; i < 5; i += 1) await tick();
        return { missing, other: note().hidden };
        """,
    )
    assert seen["missing"] == {"hidden": False, "text": "not in the app"}
    assert seen["other"] is True  # another failure leaves the thumbnail without a note
