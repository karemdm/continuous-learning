# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css

MODULE = ("components", "label", "label-canvas.js")

CANVAS = """
globalThis.Image = class { decode() { return globalThis.decoding ?? Promise.resolve(); } };
const zooms = [];
const swipes = [];
const canvas = mod.createLabelCanvas({ onZoom: (zoom) => zooms.push(zoom), onSwipe: (step) => swipes.push(step) });
const frame = canvas.element.querySelector(".canvas-frame");
const panel = (width, height) => { canvas.element.rect = { left: 0, top: 0, right: width, bottom: height, width, height, x: 0, y: 0 }; };
const wait = async () => { for (let i = 0; i < 5; i += 1) await tick(); };
"""


@needs_node
def test_the_canvas_has_its_layers_in_order_and_the_filter_is_view_only():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        const layers = frame.children.map((layer) => layer.dataset.layer);
        canvas.setTune({ brightness: 120, contrast: 80, gamma: 2 });
        const picture = canvas.element.querySelector(".canvas-img");
        const exponents = canvas.element.querySelectorAll("feFuncR, feFuncG, feFuncB").map((func) => [func.getAttribute("type"), func.getAttribute("exponent")]);
        const tuned = picture.style.filter;
        const others = frame.children.slice(1).map((layer) => layer.style.filter ?? "");
        canvas.setTune(null);
        return { layers, exponents, tuned, others, plain: picture.style.filter, inImage: picture.parentNode === canvas.layer("image") };
        """,
    )
    assert shown["layers"] == ["image", "labels", "suggestions", "errors", "heatmap", "handles"]
    assert shown["exponents"] == [["gamma", "0.5"]] * 3
    assert shown["tuned"].startswith("url(#canvas-gamma-") and shown["tuned"].endswith(
        "brightness(1.2) contrast(0.8)"
    )
    assert shown["others"] == [""] * 5 and shown["plain"] == "" and shown["inImage"] is True
    css = read_label_css()
    assert ".canvas-layer { position: absolute; inset: 0; pointer-events: none; }" in css


@needs_node
def test_the_canvas_fits_the_image_again_when_the_strips_around_it_settle():
    # the panel is measured while the strips around it are redrawn; the resize observer stays silent when it goes
    # back to its size, so the frame checks the size on the next animation frame
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        panel(400, 100);
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 200, height: 200 });
        const passing = frame.style.blockSize;
        panel(400, 300);
        await wait();
        const settled = [frame.style.blockSize, frame.style.insetInlineStart];
        const calls = zooms.length;
        await wait();
        return { passing, settled, again: zooms.length > 1, steady: zooms.length === calls };
        """,
    )
    assert shown["passing"] == "100px"
    assert shown["settled"] == ["300px", "50px"] and shown["again"] is True
    assert shown["steady"] is True  # no redraw while the size holds


@needs_node
def test_the_stage_is_a_moving_layer_only_while_it_zooms_so_a_large_image_is_drawn_sharp_after():
    # a layer that stays a moving one keeps the pixels it was first drawn with: zoomed in, a large image was blurred
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        panel(400, 300);
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 5120, height: 5120 });
        const stage = canvas.element.querySelector(".canvas-stage");
        const clock = fakeClock();
        canvas.zoomBy(1);
        const moving = stage.classList.contains("is-moving");
        await clock.advance(400);
        return { moving, still: stage.classList.contains("is-moving"), zoom: canvas.zoom() > 1 };
        """,
    )
    assert shown == {"moving": True, "still": False, "zoom": True}
    css = read_label_css()
    assert ".canvas-stage.is-moving { will-change: transform; }" in css
    assert "transform-origin: 0 0; will-change" not in css


@needs_node
def test_a_finger_or_a_pen_swipes_a_fitted_image_to_the_next_one_but_a_mouse_drag_does_nothing():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        panel(400, 300);
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 400, height: 300 });
        const press = (type, x, kind) => canvas.element.dispatchEvent(Object.assign(new Event(type, { bubbles: true }),
          { clientX: x, clientY: 100, pointerId: 1, pointerType: kind }));
        const drag = (kind, from, to) => { press("pointerdown", from, kind); press("pointermove", to, kind); press("pointerup", to, kind); };
        drag("mouse", 300, 100);
        const mouse = [...swipes];
        drag("touch", 300, 100);
        drag("pen", 100, 300);
        return { mouse, all: swipes };
        """,
    )
    assert shown["mouse"] == [] and shown["all"] == [1, -1]


@needs_node
def test_an_empty_canvas_does_not_zoom_and_says_no_image_is_shown():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        panel(400, 300);
        canvas.zoomBy(1);
        const empty = canvas.zoom();
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 400, height: 300 });
        canvas.zoomBy(1);
        const zoomed = canvas.zoom() > 1;
        canvas.clear();
        canvas.zoomBy(1);
        return { empty, zoomed, cleared: canvas.zoom() };
        """,
    )
    assert shown == {"empty": 1, "zoomed": True, "cleared": 1}


@needs_node
def test_a_waiting_cover_takes_the_pointer_until_the_first_picture_is_there():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        const cover = canvas.element.querySelector(".canvas-loading");
        const idle = cover.hidden;
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 5120, height: 3840 });
        const waiting = cover.hidden;
        canvas.element.querySelector(".canvas-img").dispatchEvent(new Event("load"));
        const loaded = cover.hidden;
        canvas.show({ thumb: "t2.jpg", src: "b.jpg", alt: "b", width: 400, height: 300 });
        const again = cover.hidden;
        canvas.clear();
        return [idle, waiting, loaded, again, cover.hidden];
        """,
    )
    assert shown == [True, False, True, False, True]
    # the cover hides the stack too, so neither the previous picture nor a shape is seen on a black canvas
    assert (
        ".canvas:has(> .canvas-loading:not([hidden])) > .canvas-stage { visibility: hidden; }"
        in read_label_css()
    )


@needs_node
def test_the_original_replaces_the_thumbnail_only_once_it_is_decoded():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        let decoded;
        globalThis.decoding = new Promise((resolve) => { decoded = resolve; });
        const picture = canvas.element.querySelector(".canvas-img");
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 5120, height: 3840 });
        await wait();
        const loading = picture.src;
        decoded();
        await wait();
        return [loading, picture.src];
        """,
    )
    assert shown == ["t.jpg", "a.jpg"]


@needs_node
def test_the_screen_sized_picture_shows_and_the_original_replaces_it_only_when_a_zoom_needs_more_pixels():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        const clock = fakeClock();
        const picture = canvas.element.querySelector(".canvas-img");
        const look = (width) => {
          frame.rect = { left: 0, top: 0, right: width, bottom: width, width, height: width, x: 0, y: 0 };
          picture.dispatchEvent(new Event("load"));
        };
        canvas.show({ thumb: "t.jpg", screen: "s.jpg", src: "o.jpg", alt: "a", width: 5120, height: 3840 });
        await wait();
        Object.assign(picture, { complete: true, naturalWidth: 2560 });
        const screen = picture.src;
        look(800);
        await wait();
        const fitted = picture.src;
        frame.rect = { left: 0, top: 0, right: 9600, bottom: 7200, width: 9600, height: 7200, x: 0, y: 0 };
        canvas.zoomBy(1);
        const moving = picture.src;
        await clock.advance(200);
        await wait();
        const zoomed = picture.src;
        canvas.show({ thumb: "u.jpg", screen: "v.jpg", src: "v.jpg", alt: "b", width: 800, height: 600 });
        await wait();
        look(9600);
        await wait();
        return [screen, fitted, moving, zoomed, picture.src];
        """,
    )
    # the original is asked for once the zoom stops; a picture no bigger than the screen is the original itself
    assert shown == ["s.jpg", "s.jpg", "s.jpg", "o.jpg", "v.jpg"]


@needs_node
def test_framing_a_small_object_zooms_on_it_and_centres_it_and_a_large_one_stays_fitted():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        panel(400, 300);
        canvas.frame([0.5, 0.5, 0.1, 0.1]);
        const empty = canvas.zoom();
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 400, height: 300 });
        canvas.frame([0.75, 0.25, 0.015625, 0.015625]);
        const stage = canvas.element.querySelector(".canvas-stage").style.transform;
        const small = canvas.zoom();
        canvas.frame([0, 0, 1, 1]);
        return { empty, small, stage, large: canvas.zoom() };
        """,
    )
    # the object (6 x 5 px at fit) takes 40% of the panel, up to the largest zoom, its centre in the middle
    assert shown["empty"] == 1 and shown["small"] == 12 and shown["large"] == 1
    assert shown["stage"] == "translate(-3437.5px, -778.125px) scale(12)"


@needs_node
def test_a_neighbour_is_preloaded_at_a_low_priority():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        const asked = [];
        globalThis.Image = class { set src(value) { asked.push([value, this.fetchPriority]); } };
        canvas.preload("b.jpg");
        return asked;
        """,
    )
    assert shown == [["b.jpg", "low"]]


@needs_node
def test_a_picture_whose_file_the_app_lacks_says_how_to_bring_it_back():
    shown = dom_run(
        MODULE,
        CANVAS
        + """
        globalThis.decoding = Promise.reject(new Error("no picture"));
        globalThis.decoding.catch(() => {});
        mockApi({ "a.jpg": { status: 409, json: { code: "image_file_missing", params: {}, detail: "not in the app" } },
          "b.jpg": { status: 500, json: { code: "unknown", params: {} } } });
        const failure = () => canvas.element.querySelector(".canvas-failure");
        canvas.show({ thumb: "t.jpg", src: "a.jpg", alt: "a", width: 20, height: 20 });
        await wait();
        const missing = failure().textContent;
        canvas.show({ thumb: "t.jpg", src: "b.jpg", alt: "b", width: 20, height: 20 });
        await wait();
        return { missing, other: failure().textContent };
        """,
    )
    assert shown["missing"] == "not in the app"
    assert shown["other"] == "ui.label.image_failed"
