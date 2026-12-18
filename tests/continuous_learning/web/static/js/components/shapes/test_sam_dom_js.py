import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-dom.js")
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
  job: async () => ({ state: "done" }),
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
def test_build_puts_the_markers_preview_and_box_mark_on_the_surface():
    found = run("""
    const s = await build();
    return [s.surface.children.slice(0, 3).map((node) => node.className), s.preview.hidden, s.boxMark.hidden,
      s.boxMark.getAttribute("aria-hidden"), s.preview.tagName];
    """)
    assert found == [["sam-preview", "sam-box", "sam-markers"], True, True, "true", "CANVAS"]


@needs_node
def test_build_makes_the_option_strip_hidden_with_its_controls_in_order():
    found = run("""
    const s = await build();
    return [s.options.hidden, s.options.children.map((node) => node.className.split(" ").at(-1)),
      s.pointsButton.dataset.mode, s.boxButton.dataset.mode,
      s.signButton.getAttribute("aria-pressed"), s.acceptButton.disabled, s.discardButton.disabled,
      s.strip.hidden, s.retryButton.hidden, s.regionButton.hidden, s.enginePicker.hidden];
    """)
    assert found == [
        True,
        ["sam-modes", "sam-engines", "sam-sign", "sam-accept", "sam-discard", "sam-strip",
         "sam-retry", "sam-region"],
        "points", "box", "false", True, True, True, True, True, True,
    ]  # fmt: skip


@needs_node
def test_build_puts_the_pill_and_the_candidate_list_on_the_surface_or_on_the_frame_of_the_host():
    found = run("""
    const plain = await build();
    const frame = document.createElement("div");
    const framed = await build({ frame });
    return [plain.surface.contains(plain.pill), plain.surface.contains(plain.popover),
      framed.surface.contains(framed.pill), frame.contains(framed.pill), frame.contains(framed.popover),
      plain.pill.hidden, plain.popover.hidden, plain.popoverList.getAttribute("role")];
    """)
    assert found == [True, True, False, True, True, True, True, "radiogroup"]


@needs_node
def test_clicking_a_mode_button_sets_the_mode_keeps_it_and_presses_it():
    found = run("""
    const { readSetting } = await import(URLS.store);
    const s = await build();
    mod.wireSamOptions(s);
    s.boxButton.click();
    return [s.mode, readSetting("sam_mode"), s.boxButton.getAttribute("aria-pressed"),
      s.pointsButton.getAttribute("aria-pressed")];
    """)
    assert found == ["box", "box", "true", "false"]


@needs_node
def test_a_click_with_the_mouse_lets_go_of_the_button_so_the_keys_still_act_on_the_mask():
    found = run("""
    const s = await build();
    mod.wireSamOptions(s);
    s.boxButton.focus();
    const key = Object.assign(new Event("click", { bubbles: true }), { detail: 0 });
    s.boxButton.dispatchEvent(key);
    const afterKey = document.activeElement === s.boxButton;
    s.pointsButton.focus();
    s.pointsButton.dispatchEvent(Object.assign(new Event("click", { bubbles: true }), { detail: 1 }));
    return [afterKey, document.activeElement === s.pointsButton];
    """)
    assert found == [True, False]


@needs_node
def test_clicking_the_sign_button_toggles_the_negative_sign():
    found = run("""
    const s = await build({ coarse: () => true });
    mod.wireSamOptions(s);
    s.signButton.click();
    const first = [s.negative, s.signButton.textContent, s.signButton.getAttribute("aria-pressed")];
    s.signButton.click();
    return [first, s.negative, s.signButton.textContent];
    """)
    assert found == [[True, "ui.sam.sign.negative", "true"], False, "ui.sam.sign.positive"]


@needs_node
def test_clicking_an_engine_switches_the_network_but_the_one_in_use_does_nothing():
    found = run("""
    const { paintEngines } = await import(URLS.paint);
    const s = await build();
    s.engines = [{ component: "sam21", licence: "A", research_only: false },
      { component: "mobilesam", licence: "B", research_only: false }];
    s.imageId = "i1";
    paintEngines(s);
    mod.wireSamOptions(s);
    s.enginePicker.children[0].click();
    const same = [s.engine, log.prepares.length];
    s.enginePicker.children[1].click();
    return [same, s.engine, log.prepares.map((call) => call.engine)];
    """)
    assert found == [["sam21", 0], "mobilesam", ["mobilesam"]]


@needs_node
def test_the_accept_and_discard_buttons_keep_or_drop_the_candidate():
    found = run("""
    const s = ready(await build());
    mod.wireSamOptions(s);
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 3, 3) }];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.acceptButton.click();
    await settle();
    const kept = [log.commits.length, s.points.length];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.discardButton.click();
    return [kept, s.points.length, log.say];
    """)
    assert found == [[1, 0], 0, ["ui.sam.accepted_polygon", "ui.sam.discarded"]]


@needs_node
def test_the_retry_and_region_buttons_prepare_again_and_use_the_region():
    found = run("""
    const s = await build({ hasRegion: () => true });
    s.imageId = "i1"; s.status = "failed";
    mod.wireSamOptions(s);
    s.retryButton.click();
    s.regionButton.click();
    await settle();
    return [log.prepares.length, log.region, s.status];
    """)
    assert found == [1, 1, "ready"]


@needs_node
def test_the_pill_cancel_stops_the_job_and_its_activity_button_opens_the_activity_panel():
    found = run("""
    const s = await build();
    s.imageId = "i1"; s.status = "preparing"; s.job = { id: "j9", ahead: 1 };
    mod.wireSamOptions(s);
    let opened = 0;
    const activity = document.createElement("button");
    activity.id = "activity-button";
    activity.addEventListener("click", () => { opened += 1; });
    document.body.append(activity);
    s.pillRuns.click();
    s.pillCancel.click();
    await settle();
    return [opened, log.cancels, s.status, s.job];
    """)
    assert found == [1, ["j9"], "idle", None]


@needs_node
def test_clicking_a_candidate_in_the_list_chooses_it():
    found = run("""
    const s = await build();
    s.candidates = [1, 2, 3].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    const { paint } = await import(URLS.paint);
    paint(s);
    mod.wireSamOptions(s);
    s.popoverList.children[2].click();
    const third = [s.chosen, log.say];
    s.popoverList.click();
    return [third, s.chosen];
    """)
    assert found == [[2, ["ui.sam.candidate.whole"]], 2]


@needs_node
def test_a_mouse_click_on_a_candidate_gives_the_keys_back_to_the_canvas_and_a_key_press_does_not():
    found = run("""
    const focused = [];
    const frame = document.createElement("div");
    frame.focus = (options) => focused.push(options);
    const s = await build({ frame });
    s.candidates = [1, 2, 3].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    const { paint } = await import(URLS.paint);
    paint(s);
    mod.wireSamOptions(s);
    s.popoverList.children[1].click();
    const byKey = focused.length;
    const click = Object.assign(new Event("click", { bubbles: true }), { detail: 1 });
    s.popoverList.children[0].dispatchEvent(click);
    return [byKey, focused, s.chosen];
    """)
    assert found == [0, [{"preventScroll": True}], 0]


@needs_node
def test_a_press_on_the_candidates_or_the_pill_never_reaches_the_canvas_around():
    found = run("""
    const frame = document.createElement("div");
    const reached = [];
    for (const type of ["pointerdown", "dblclick"]) {
      frame.addEventListener(type, () => reached.push(type));
    }
    const s = await build({ frame });
    const types = ["pointerdown", "dblclick"];
    const presses = [s.popoverList, s.pillCancel].flatMap((node) => types.map((type) => {
      node.dispatchEvent(new Event(type, { bubbles: true }));
      return reached.length;
    }));
    frame.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    return [presses, reached];
    """)
    assert found == [[0, 0, 0, 0], ["pointerdown"]]


@needs_node
def test_load_engines_keeps_the_networks_the_server_offers_and_draws_the_picker():
    found = run("""
    const s = await build();
    s.service.engines = async () => [{ component: "sam21", licence: "A", research_only: false },
      { component: "mobilesam", licence: "B", research_only: true }];
    mod.loadEngines(s);
    await settle();
    return [s.engines.length, s.engine, s.enginePicker.hidden, s.enginePicker.children.length];
    """)
    assert found == [2, "sam21", False, 2]


@needs_node
def test_load_engines_goes_back_to_the_default_when_the_kept_network_is_not_offered():
    found = run("""
    const s = await build();
    s.engine = "gone";
    s.service.engines = async () => [{ component: "sam21", licence: "A", research_only: false }];
    mod.loadEngines(s);
    await settle();
    return s.engine;
    """)
    assert found == "sam21"


@needs_node
def test_load_engines_survives_a_server_without_the_list_or_a_refused_request():
    found = run("""
    const without = await build();
    delete without.service.engines;
    mod.loadEngines(without);
    const refused = await build();
    refused.service.engines = async () => { throw new Error("offline"); };
    mod.loadEngines(refused);
    const empty = await build();
    empty.service.engines = async () => null;
    mod.loadEngines(empty);
    await settle();
    return [without.engines, refused.engines, empty.engines, empty.engine];
    """)
    assert found == [[], [], [], "sam21"]
