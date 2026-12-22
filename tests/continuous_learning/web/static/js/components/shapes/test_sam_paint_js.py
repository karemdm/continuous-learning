import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-paint.js")
SHAPES = STATIC_DIR.joinpath("js", "components", "shapes")
URLS = {
    name: SHAPES.joinpath(f"sam-{name}.js").as_uri()
    for name in ("state", "dom", "job", "paint", "keep", "api", "pointer")
}
URLS["store"] = STATIC_DIR.joinpath("js", "shell", "store.js").as_uri()
SETUP = (
    "const URLS = "
    + json.dumps(URLS)
    + ";\n"
    + r"""
globalThis.CSS = { escape: (text) => String(text) };
const ctx = new Proxy({}, {
  get: (target, key) => (key === "createImageData"
    ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) })
    : target[key] ?? (() => {})),
  set: (target, key, value) => { target[key] = value; return true; },
});
Element.prototype.getContext = () => ctx;
const log = { say: [], commits: [], huds: 0, next: [], prepares: [], decodes: [], cancels: [], outlines: [],
  puts: [], timers: [], cleared: [], region: 0, closes: 0 };
ctx.putImageData = (picture, x, y) => log.puts.push({ data: [...picture.data], x, y });
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms) => { log.timers.push({ fn, ms }); return log.timers.length; };
globalThis.clearTimeout = (id) => log.cleared.push(id);
const settle = () => new Promise((done) => realTimeout(done, 0));
const SQUARE = { points: [[0, 0], [0.5, 0.001], [1, 0], [1, 1], [0, 1]], holes: [] };
const bitsOf = (x, y, w, h) => ({ x, y, w, h, count: w * h,
  packed: new Uint8Array(Math.ceil((w * h) / 8)).fill(255), grid: { width: 100, height: 100 } });
const makeService = (over = {}) => ({
  prepare: async (ids, consent, engine) => {
    log.prepares.push({ ids, consent, engine });
    return { ready: Object.fromEntries(ids.map((id) => [id, true])), encode_seconds: 3 };
  },
  job: async () => jobOut({ state: "done" }),
  cancel: async (id) => { log.cancels.push(id); },
  decode: async (body) => {
    log.decodes.push(body);
    return { candidates: [{ area: 0.1, png: "AA" }], best: 0 };
  },
  outline: async (body) => { log.outlines.push(body); return { polygons: [SQUARE] }; },
  consent: async () => false,
  engines: async () => [],
  close: () => { log.closes += 1; },
  ...over,
});
const makeHost = (over = {}) => ({
  surface: document.createElement("div"),
  layer: {
    grid: () => ({ width: 100, height: 100 }),
    decode: async (url) => (url.endsWith("BAD") ? null : bitsOf(0, 0, 10, 10)),
    tinted: () => ({}),
  },
  service: makeService(),
  currentClass: () => ({ id: "c1", name: "cat", color: "#ff0000" }),
  classOf: (id) => ({ id, color: "#ff0000" }),
  coarse: () => false,
  hasRegion: () => false,
  useRegion: () => { log.region += 1; },
  say: (key) => log.say.push(key),
  paintHud: () => { log.huds += 1; },
  nextReady: (on) => log.next.push(on),
  picture: () => null,
  shapes: () => [],
  newId: () => "m1",
  commit: (list, kind, select) => log.commits.push({ list, kind, select }),
  imageSize: () => ({ width: 100, height: 100 }),
  toImage: (e) => [e.clientX / 200, e.clientY / 100],
  ...over,
});
const build = async (over = {}, tool = "segment") => {
  const { createState } = await import(URLS.state);
  const { buildSamDom } = await import(URLS.dom);
  const s = createState(makeHost(over));
  buildSamDom(s);
  s.tool = tool;
  return s;
};
const ready = (s, id = "i1") => { s.imageId = id; s.ready.add(id); s.status = "ready"; return s; };
const ev = (type, x, y, extra = {}) => Object.assign(new Event(type, { bubbles: true, cancelable: true }),
  { button: 0, clientX: x, clientY: y, pointerId: 1, ...extra });
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_tool_takes_the_pointer_only_as_segment_with_a_service():
    found = run("""
    const on = await build();
    const other = await build({}, "brush");
    const none = await build({ service: null });
    return [mod.active(on), mod.active(other), mod.active(none)];
    """)
    assert found == [True, False, False]


@needs_node
def test_the_engine_picker_is_hidden_for_fewer_than_two_networks():
    found = run("""
    const s = await build();
    mod.paintEngines(s);
    const none = s.enginePicker.hidden;
    s.engines = [{ component: "sam21", licence: "Apache", research_only: false }];
    mod.paintEngines(s);
    return [none, s.enginePicker.hidden, s.enginePicker.children.length];
    """)
    assert found == [True, True, 1]


@needs_node
def test_the_engine_picker_shows_a_button_per_network_a_chip_only_for_research_weights_and_the_one_in_use():
    found = run("""
    const s = await build();
    s.engines = [{ component: "sam21", licence: "Apache", research_only: false },
      { component: "mobilesam", licence: "Research", research_only: true }];
    mod.paintEngines(s);
    return { hidden: s.enginePicker.hidden, label: s.enginePicker.getAttribute("aria-label"),
      buttons: s.enginePicker.children.map((button) => [button.dataset.engine,
        button.getAttribute("aria-pressed"), button.title, button.children[0].textContent,
        button.children[1]?.textContent ?? null,
        button.children[1]?.classList.contains("is-restricted") ?? null]) };
    """)
    assert found == {
        "hidden": False,
        "label": "ui.sam.engine.label",
        "buttons": [
            ["sam21", "true", "", "ui.sam.engine.sam21", None, None],
            [
                "mobilesam",
                "false",
                "",
                "ui.sam.engine.mobilesam",
                "Research",
                True,
            ],
        ],
    }


@needs_node
def test_a_network_whose_component_is_not_installed_is_marked_in_the_picker():
    found = run("""
    const s = await build();
    s.engines = [{ component: "sam21", licence: "Apache", installed: true },
      { component: "samhq", licence: "Apache", installed: false }];
    mod.paintEngines(s);
    return s.enginePicker.children.map((button) => [button.classList.contains("is-missing"),
      button.children.length, button.children.at(-1).textContent]);
    """)
    assert found == [[False, 1, "ui.sam.engine.sam21"], [True, 2, "ui.sam.engine.not_installed"]]


@needs_node
def test_switching_the_engine_keeps_it_cancels_the_job_and_prepares_the_image_again():
    found = run("""
    const { readSetting } = await import(URLS.store);
    const s = ready(await build());
    s.job = jobOut({ id: "j3" });
    s.candidates = [{ area: 0.1 }];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.service.prepare = async (ids, consent, engine) => {
      log.prepares.push({ ids, engine });
      return { ready: { i1: false }, job: jobOut({ id: "j4" }) };
    };
    mod.setEngine(s, "mobilesam");
    return { engine: s.engine, kept: readSetting("sam_engine"), cancels: log.cancels, ready: s.ready.size,
      candidates: s.candidates, points: s.points.length, status: s.status, job: s.job,
      prepares: log.prepares, asked: s.asked };
    """)
    assert found == {
        "engine": "mobilesam",
        "kept": "mobilesam",
        "cancels": ["j3"],
        "ready": 0,
        "candidates": [],
        "points": 1,
        "status": "preparing",
        "job": None,
        "prepares": [{"ids": ["i1"], "engine": "mobilesam"}],
        "asked": 1,
    }


@needs_node
def test_the_option_strip_is_hidden_unless_the_tool_is_active():
    found = run("""
    const on = await build();
    mod.paintOptions(on);
    const off = await build({}, "select");
    mod.paintOptions(off);
    return [on.options.hidden, off.options.hidden];
    """)
    assert found == [False, True]


@needs_node
def test_the_surface_shows_busy_only_while_the_network_works():
    found = run("""
    const s = await build();
    const busy = () => { mod.paintOptions(s); return s.surface.classList.contains("is-sam-busy"); };
    const idle = busy();
    s.status = "preparing";
    const preparing = busy();
    s.status = "ready"; s.slow = true;
    const slow = busy();
    s.slow = false; s.tracing = true;
    const tracing = busy();
    s.tracing = false;
    const done = busy();
    s.status = "preparing"; s.tool = "select";
    return [idle, preparing, slow, tracing, done, busy()];
    """)
    assert found == [False, True, True, True, False, False]


@needs_node
def test_accept_and_discard_are_enabled_only_with_a_candidate_and_a_prompt():
    found = run("""
    const s = await build();
    mod.paintOptions(s);
    const bare = [s.acceptButton.disabled, s.discardButton.disabled];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    mod.paintOptions(s);
    const prompted = [s.acceptButton.disabled, s.discardButton.disabled];
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 4, 4) }];
    mod.paintOptions(s);
    const withMask = [s.acceptButton.disabled, s.discardButton.disabled];
    s.tracing = true;
    mod.paintOptions(s);
    return [bare, prompted, withMask, s.acceptButton.disabled];
    """)
    assert found == [[True, True], [True, False], [False, False], True]


@needs_node
def test_the_strip_says_the_failure_in_red_and_the_retry_button_shows_for_a_failed_image():
    found = run("""
    const s = await build();
    mod.paintOptions(s);
    const calm = [s.strip.hidden, s.retryButton.hidden, s.strip.classList.contains("is-error")];
    s.status = "failed"; s.failure = "ui.sam.failed";
    mod.paintOptions(s);
    return [calm, s.strip.hidden, s.strip.textContent, s.strip.title, s.retryButton.hidden,
      s.retryButton.textContent, s.strip.classList.contains("is-error")];
    """)
    assert found == [[True, True, False], False, "ui.sam.failed", "ui.sam.failed", False, "ui.retry", True]


@needs_node
def test_the_strip_warns_about_a_wide_mask_and_about_a_slow_decode():
    found = run("""
    const s = await build();
    s.candidates = [{ area: 0.95, bits: bitsOf(0, 0, 4, 4) }];
    mod.paintOptions(s);
    const wide = s.strip.textContent;
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 4, 4) }];
    mod.paintOptions(s);
    const narrow = s.strip.hidden;
    s.slow = true;
    mod.paintOptions(s);
    const first = s.strip.textContent;
    s.decoded = true;
    mod.paintOptions(s);
    return [wide, narrow, first, s.strip.textContent];
    """)
    assert found == ["ui.sam.wide", True, "ui.sam.decoding_first", "ui.sam.decoding"]


@needs_node
def test_the_sign_button_shows_on_touch_and_the_region_button_when_there_is_a_region():
    found = run("""
    const mouse = await build();
    mod.paintOptions(mouse);
    const touch = await build({ coarse: () => true, hasRegion: () => true });
    touch.negative = true;
    mod.paintOptions(touch);
    return [mouse.signButton.hidden, mouse.regionButton.hidden, touch.signButton.hidden,
      touch.regionButton.hidden, touch.signButton.textContent, touch.signButton.getAttribute("aria-pressed")];
    """)
    assert found == [True, True, False, False, "ui.sam.sign.negative", "true"]


@needs_node
def test_markers_stand_where_the_points_are_with_their_sign_and_hollow_until_ready():
    found = run("""
    const s = await build();
    s.points = [{ point: [0.25, 0.5], positive: true }, { point: [0.1, 0.9], positive: false }];
    mod.paintMarkers(s);
    const describe = () => s.markers.children.map((marker) => [marker.className, marker.style.left,
      marker.style.top, marker.dataset.index, marker.children[0].textContent === "+", marker.hidden]);
    const waiting = describe();
    s.status = "ready";
    mod.paintMarkers(s);
    return [waiting, describe()[0][0]];
    """)
    assert found == [
        [
            ["sam-marker is-positive is-waiting", "25%", "50%", "0", True, False],
            ["sam-marker is-negative is-waiting", "10%", "90%", "1", False, False],
        ],
        "sam-marker is-positive",
    ]


@needs_node
def test_markers_are_hollow_while_a_slow_decode_runs_and_hidden_when_the_tool_is_not_active():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.slow = true;
    mod.paintMarkers(s);
    const slow = s.markers.children[0].classList.contains("is-waiting");
    s.tool = "select";
    mod.paintMarkers(s);
    return [slow, s.markers.children[0].hidden];
    """)
    assert found == [True, True]


@needs_node
def test_the_box_is_drawn_as_percent_of_the_image_and_the_one_being_dragged_wins():
    found = run("""
    const s = await build();
    mod.paintMarkers(s);
    const none = s.boxMark.hidden;
    s.box = [0.1, 0.2, 0.5, 0.6];
    mod.paintMarkers(s);
    const style = () => [s.boxMark.hidden, s.boxMark.style.left, s.boxMark.style.top, s.boxMark.style.width,
      s.boxMark.style.height].map(String);
    const kept = style();
    s.gesture = { box: [0, 0, 0.25, 0.5] };
    mod.paintMarkers(s);
    const dragged = style();
    s.tool = "select";
    mod.paintMarkers(s);
    return [none, kept, dragged, s.boxMark.hidden];
    """)
    assert found == [
        True,
        ["false", "10%", "20%", "40%", "40%"],
        ["false", "0%", "0%", "25%", "50%"],
        True,
    ]


@needs_node
def test_paint_tells_the_screen_about_the_next_image_only_when_it_changes():
    found = run("""
    const s = await build();
    s.nextId = "i2";
    mod.paint(s);
    s.ready.add("i2");
    mod.paint(s);
    mod.paint(s);
    s.tool = "select";
    mod.paint(s);
    return [log.next, log.huds];
    """)
    assert found == [[True, False], 4]


@needs_node
def test_the_preview_draws_the_candidate_in_the_class_colour_with_a_solid_edge():
    found = run("""
    const s = await build();
    s.candidates = [{ area: 0.1, bits: bitsOf(2, 1, 3, 3) }];
    s.chosen = 0;
    mod.paint(s);
    const put = log.puts.at(-1);
    const pixel = (index) => put.data.slice(index * 4, index * 4 + 4);
    return { hidden: s.preview.hidden, size: [s.preview.width, s.preview.height], at: [put.x, put.y],
      corner: pixel(0), centre: pixel(4) };
    """)
    assert found == {
        "hidden": False,
        "size": [100, 100],
        "at": [2, 1],
        "corner": [255, 0, 0, 255],
        "centre": [255, 0, 0, 128],
    }


@needs_node
def test_the_preview_is_hidden_without_a_candidate_or_when_the_tool_is_not_active():
    found = run("""
    const s = await build();
    mod.paint(s);
    const bare = s.preview.hidden;
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 3, 3) }];
    mod.paint(s);
    const shown = s.preview.hidden;
    s.tool = "select";
    mod.paint(s);
    return [bare, shown, s.preview.hidden];
    """)
    assert found == [True, False, True]


@needs_node
def test_the_pill_shows_while_the_image_is_prepared_with_its_text_and_cancel_button():
    found = run("""
    const s = await build();
    s.imageId = "i1"; s.status = "preparing"; s.seconds = 7.6; s.job = jobOut({ id: "j1", ahead: 0 });
    mod.paint(s);
    const first = [s.pill.hidden, s.pillText.textContent, s.pillRuns.hidden, s.pillCancel.hidden,
      s.pillCancel.textContent];
    s.job = jobOut({ id: "j1", ahead: 3 });
    mod.paint(s);
    const queued = [s.pillText.textContent, s.pillRuns.hidden];
    s.job = null;
    mod.paint(s);
    const noJob = s.pillCancel.hidden;
    s.status = "ready";
    mod.paint(s);
    return [first, queued, noJob, s.pill.hidden];
    """)
    assert found == [
        [False, "ui.sam.preparing.about", True, False, "ui.sam.cancel"],
        ["ui.sam.preparing.waiting", False],
        True,
        True,
    ]


@needs_node
def test_the_candidate_list_shows_one_button_per_candidate_with_the_best_marked():
    found = run("""
    const s = await build();
    s.candidates = [1, 2, 3].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    s.chosen = 2; s.best = 1;
    mod.paint(s);
    return { hidden: s.popover.hidden, label: s.popoverList.getAttribute("aria-label"),
      hint: s.popoverHint.textContent,
      buttons: s.popoverList.children.map((button) => [button.dataset.index,
        button.getAttribute("aria-checked"), button.children[1].textContent,
        button.children.length, button.children[0].width, button.title]) };
    """)
    assert found == {
        "hidden": False,
        "label": "ui.sam.candidates",
        "hint": "ui.sam.candidates_hint",
        "buttons": [
            ["0", "false", "1 ui.sam.candidate.part", 2, 64, "ui.sam.candidate.part_hint"],
            ["1", "false", "2 ui.sam.candidate.piece", 3, 64, "ui.sam.candidate.piece_hint"],
            ["2", "true", "3 ui.sam.candidate.whole", 2, 64, "ui.sam.candidate.whole_hint"],
        ],
    }


@needs_node
def test_the_candidate_list_stays_closed_with_one_candidate_or_a_candidate_without_a_picture():
    found = run("""
    const s = await build();
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 4, 4) }];
    mod.paint(s);
    const one = s.popover.hidden;
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 4, 4) }, { area: 0.2, bits: null }];
    mod.paint(s);
    return [one, s.popover.hidden];
    """)
    assert found == [True, True]


@needs_node
def test_the_candidate_list_sits_right_of_the_box_inside_the_frame():
    found = run("""
    const frame = document.createElement("div");
    frame.rect = { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
    const s = await build({ frame });
    s.box = [0.1, 0.4, 0.2, 0.6];
    s.boxMark.rect = { left: 100, top: 280, right: 120, bottom: 300, width: 20, height: 20 };
    s.preview.rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
    s.candidates = [1, 2].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    mod.paint(s);
    return [frame.contains(s.popover), frame.contains(s.pill), s.popover.style.left];
    """)
    assert found == [True, True, "128px"]


@needs_node
def test_the_candidate_list_moves_to_the_left_of_the_box_when_the_right_has_no_room():
    found = run("""
    const frame = document.createElement("div");
    frame.rect = { left: 0, top: 0, right: 400, bottom: 600, width: 400, height: 600 };
    const s = await build({ frame });
    s.box = [0.8, 0.4, 0.9, 0.6];
    s.boxMark.rect = { left: 340, top: 280, right: 360, bottom: 300, width: 20, height: 20 };
    s.preview.rect = { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 };
    s.popover.rect = { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 };
    s.candidates = [1, 2].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    mod.paint(s);
    return [s.popover.style.left, s.popover.style.top];
    """)
    assert found == ["232px", "240px"]


@needs_node
def test_choose_picks_a_candidate_and_says_its_name_but_ignores_a_place_out_of_range():
    found = run("""
    const s = await build();
    s.candidates = [1, 2, 3].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    mod.choose(s, 1);
    const picked = [s.chosen, log.say];
    mod.choose(s, 3);
    mod.choose(s, -1);
    return [picked, s.chosen, log.say.length];
    """)
    assert found == [[1, ["ui.sam.candidate.piece"]], 1, 1]


@needs_node
def test_the_candidate_list_stands_beside_the_whole_object_not_only_beside_the_click():
    found = run("""
    const frame = document.createElement("div");
    frame.rect = { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
    const s = await build({ frame });
    s.box = [0.28, 0.48, 0.31, 0.52];
    s.boxMark.rect = { left: 230, top: 290, right: 250, bottom: 310, width: 20, height: 20 };
    s.preview.rect = { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
    s.popover.rect = { left: 0, top: 0, right: 100, bottom: 100, width: 100, height: 100 };
    s.candidates = [1, 2].map(() => ({ area: 0.2, bits: bitsOf(20, 40, 40, 20) }));
    s.status = "ready";
    mod.paint(s);
    return [s.popover.style.left, s.popover.style.top];
    """)
    assert found == ["488px", "250px"]


@needs_node
def test_a_point_has_no_remove_hint_while_the_list_is_open_or_right_after_it_was_placed():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.2, 0.2], positive: true }, { point: [0.5, 0.5], positive: true }];
    s.fresh = true;
    mod.paintMarkers(s);
    const fresh = s.markers.children.map((marker) => marker.title);
    s.fresh = false;
    s.candidates = [1, 2].map(() => ({ area: 0.2, bits: bitsOf(1, 1, 4, 4) }));
    mod.paintMarkers(s);
    const open = s.markers.children.map((marker) => marker.title);
    s.candidates = [];
    mod.paintMarkers(s);
    return [fresh, open, s.markers.children.map((marker) => marker.title)];
    """)
    assert found == [
        ["ui.sam.marker.remove", ""],
        ["", ""],
        ["ui.sam.marker.remove", "ui.sam.marker.remove"],
    ]


@needs_node
def test_the_pill_says_the_weights_download_while_they_come_in():
    found = run("""
    const s = await build();
    s.imageId = "i1"; s.status = "preparing"; s.downloading = true; s.job = jobOut({ id: "j1", ahead: 0 });
    mod.paint(s);
    const first = s.pillText.textContent;
    s.job = jobOut({ id: "j1", ahead: 2 });
    mod.paint(s);
    return [first, s.pillText.textContent];
    """)
    assert found == ["ui.sam.preparing.download", "ui.sam.preparing.waiting"]
