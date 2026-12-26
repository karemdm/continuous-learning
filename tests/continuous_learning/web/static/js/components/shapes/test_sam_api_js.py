import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-api.js")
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
def test_the_state_methods_give_the_option_strip_and_whether_the_tool_is_active():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    const on = api.active();
    s.tool = "select";
    return [api.options === s.options, on, api.active()];
    """)
    assert found == [True, True, False]


@needs_node
def test_busy_tells_a_prompt_from_no_prompt_and_only_for_the_active_tool():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    const bare = api.busy();
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const point = api.busy();
    s.points = []; s.box = [0, 0, 1, 1];
    const box = api.busy();
    s.tool = "select";
    return [bare, point, box, api.busy()];
    """)
    assert found == [False, True, True, False]


@needs_node
def test_has_candidates_is_true_only_with_a_mask_waiting_on_the_active_tool():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    const bare = api.hasCandidates();
    s.candidates = [{ area: 0.1 }];
    const waiting = api.hasCandidates();
    s.tool = "select";
    return [bare, waiting, api.hasCandidates()];
    """)
    assert found == [False, True, False]


@needs_node
def test_choosing_the_tool_prepares_the_image_and_shows_the_strip():
    found = run("""
    const s = await build({}, "select");
    s.imageId = "i1";
    const api = mod.samStateApi(s);
    api.setTool("segment");
    await settle();
    return [s.tool, s.options.hidden, log.prepares.map((call) => call.ids), s.status];
    """)
    assert found == ["segment", False, [["i1"]], "ready"]


@needs_node
def test_choosing_the_tool_does_not_prepare_an_image_that_is_already_preparing_or_ready():
    found = run("""
    const s = await build({}, "select");
    s.imageId = "i1"; s.status = "preparing";
    mod.samStateApi(s).setTool("segment");
    const ok = await build({}, "select");
    ok.imageId = "i1"; ok.status = "ready";
    mod.samStateApi(ok).setTool("segment");
    return log.prepares.length;
    """)
    assert found == 0


@needs_node
def test_leaving_the_tool_drops_the_gesture_and_hides_the_strip():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    api.setTool("segment");
    s.gesture = { id: 1 };
    api.setTool("brush");
    return [s.tool, s.gesture, s.options.hidden, log.prepares.length];
    """)
    assert found == ["brush", None, True, 0]


@needs_node
def test_a_new_image_resets_the_prompts_the_job_and_the_failure_and_prepares_it():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.job = jobOut({ id: "j1" }); s.failure = "broken";
    mod.samStateApi(s).setImage("i2", "i3");
    await settle();
    return [s.imageId, s.nextId, s.points, s.job, s.failure, log.prepares.map((call) => call.ids),
      log.cleared.length > 0, s.status];
    """)
    assert found == ["i2", "i3", [], None, None, [["i2", "i3"]], True, "ready"]


@needs_node
def test_leaving_an_image_stops_its_encoder_unless_it_also_encodes_the_new_image():
    found = run("""
    const s = ready(await build({}, "select"));
    const api = mod.samStateApi(s);
    s.job = jobOut({ id: "j1", state: "queued", params: { images: "i1" } });
    api.setImage("i0", null);
    s.job = jobOut({ id: "j2", state: "running", params: { images: "i0,i5" } });
    api.setImage("i5", null);
    s.job = jobOut({ id: "j3", state: "done", params: { images: "i5" } });
    api.setImage("i6", null);
    await settle();
    return log.cancels;
    """)
    assert found == ["j1"]


@needs_node
def test_an_image_whose_encoding_is_cached_is_ready_at_once_and_an_unknown_one_is_idle():
    found = run("""
    const s = await build({}, "select");
    s.ready.add("cached");
    const api = mod.samStateApi(s);
    api.setImage("cached", null);
    const known = s.status;
    api.setImage("fresh", null);
    const unknown = s.status;
    api.setImage(null, null);
    return [known, unknown, s.status, log.prepares.length];
    """)
    assert found == ["ready", "idle", "idle", 0]


@needs_node
def test_setting_the_same_image_and_next_image_again_changes_nothing():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    api.setImage("i1", "i2");
    await settle();
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const before = log.prepares.length;
    api.setImage("i1", "i2");
    return [s.points.length, log.prepares.length === before];
    """)
    assert found == [1, True]


@needs_node
def test_the_hud_says_how_to_start_then_what_to_do_with_the_candidates():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    const start = api.hud();
    s.candidates = [{ area: 0.1 }];
    const withMask = api.hud();
    return [start, withMask.key, withMask.params];
    """)
    assert found == [
        {"key": "ui.sam.hud.start", "params": {"name": "cat"}, "count": "", "message": False},
        "ui.sam.hud.candidates",
        {"name": "cat"},
    ]


@needs_node
def test_the_hud_says_a_wide_mask_and_a_slow_decode_as_a_message():
    # in the option strip these messages took a new row and moved the image under the pointer
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    s.candidates = [{ area: 0.95 }];
    const wide = api.hud();
    s.slow = true;
    const first = api.hud().key;
    s.decoded = true;
    return [wide.key, wide.message, first, api.hud().key, api.hud().message];
    """)
    assert found == ["ui.sam.wide", True, "ui.sam.decoding_first", "ui.sam.decoding", True]


@needs_node
def test_the_hud_counts_the_prompts_and_has_no_count_before_the_first_one():
    found = run("""
    const s = await build();
    const api = mod.samStateApi(s);
    s.points = [{ point: [0.1, 0.1], positive: true }];
    s.box = [0, 0, 1, 1];
    const counted = api.hud().count;
    const touch = await build({ coarse: () => true, currentClass: () => null });
    const hud = mod.samStateApi(touch).hud();
    return [counted, hud.count, hud.params];
    """)
    assert found == ["ui.sam.prompts.points, ui.sam.prompts.box", "", {"name": ""}]


@needs_node
def test_remove_last_takes_the_last_point_then_the_box_then_says_there_is_nothing():
    found = run("""
    const s = ready(await build());
    const api = mod.samActApi(s);
    s.points = [{ point: [0.1, 0.1], positive: true }, { point: [0.2, 0.2], positive: false }];
    s.box = [0, 0, 1, 1];
    const steps = [api.removeLast(), s.points.length, s.box !== null];
    steps.push(api.removeLast(), s.points.length, s.box !== null);
    steps.push(api.removeLast(), s.box !== null);
    steps.push(api.removeLast());
    await settle();
    return [steps, log.decodes.length];
    """)
    assert found == [[True, 1, True, True, 0, True, True, False, False], 2]


@needs_node
def test_remove_last_decodes_what_is_left_and_clears_the_candidates_when_nothing_is_left():
    found = run("""
    const s = ready(await build());
    const api = mod.samActApi(s);
    s.points = [{ point: [0.1, 0.1], positive: true }, { point: [0.2, 0.2], positive: true }];
    api.removeLast();
    await settle();
    const left = [log.decodes.at(-1).points, s.candidates.length];
    api.removeLast();
    await settle();
    return [left, s.candidates.length, log.decodes.length];
    """)
    assert found == [[[[0.1, 0.1, 1]], 1], 0, 1]


@needs_node
def test_walk_moves_between_the_candidates_around_the_ends_and_says_the_name():
    found = run("""
    const s = await build();
    const api = mod.samActApi(s);
    s.candidates = [1, 2, 3].map((n) => ({ area: n / 10, bits: bitsOf(n, n, 4, 4) }));
    s.chosen = 0;
    const steps = [];
    for (const step of [1, 1, 1, -1]) { steps.push(api.walk(step), s.chosen); }
    return [steps, log.say];
    """)
    assert found == [
        [True, 1, True, 2, True, 0, True, 2],
        [
            "ui.sam.candidate.piece",
            "ui.sam.candidate.whole",
            "ui.sam.candidate.part",
            "ui.sam.candidate.whole",
        ],
    ]


@needs_node
def test_walk_has_nothing_to_walk_with_fewer_than_two_candidates():
    found = run("""
    const s = await build();
    const api = mod.samActApi(s);
    const none = api.walk(1);
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 2, 2) }];
    return [none, api.walk(1), s.chosen, log.say];
    """)
    assert found == [False, False, 0, []]


@needs_node
def test_escape_drops_the_prompts_and_reports_whether_there_was_something_to_stop():
    found = run("""
    const s = ready(await build());
    const api = mod.samActApi(s);
    const nothing = api.escape();
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const dropped = api.escape();
    const off = await build({}, "select");
    off.points = [{ point: [0.5, 0.5], positive: true }];
    const inactive = mod.samActApi(off).escape();
    return [nothing, dropped, s.points, inactive, off.points.length, log.say];
    """)
    assert found == [False, True, [], False, 1, ["ui.sam.discarded"]]


@needs_node
def test_accept_and_discard_of_the_api_act_on_the_current_candidate_and_prompts():
    found = run("""
    const s = ready(await build());
    const api = mod.samActApi(s);
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 3, 3) }];
    const kept = api.accept();
    await settle();
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const dropped = api.discard();
    return [kept, dropped, log.commits.length, log.say];
    """)
    assert found == [True, True, 1, ["ui.sam.accepted_polygon", "ui.sam.discarded"]]


@needs_node
def test_cancel_drops_the_gesture_and_the_prompts_without_saying_anything():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.gesture = { id: 1 };
    mod.samActApi(s).cancel();
    return [s.gesture, s.points, log.say];
    """)
    assert found == [None, [], []]


@needs_node
def test_refresh_writes_the_engine_picker_and_the_strip_again():
    found = run("""
    const s = await build();
    s.engines = [{ component: "sam21", licence: "A", research_only: false },
      { component: "mobilesam", licence: "B", research_only: false }];
    const before = log.huds;
    mod.samActApi(s).refresh();
    return [s.enginePicker.children.length, s.enginePicker.hidden, s.options.hidden, log.huds - before];
    """)
    assert found == [2, False, False, 1]


@needs_node
def test_close_stops_following_the_encoder_and_asks_the_server_to_stop_the_worker():
    found = run("""
    const s = await build();
    s.pollTimer = 42;
    mod.samActApi(s).close();
    return [log.cleared, log.closes];
    """)
    assert found == [[42], 1]


@needs_node
def test_close_without_a_service_does_not_fail():
    found = run("""
    const s = await build({ service: null });
    s.pollTimer = 7;
    mod.samActApi(s).close();
    return [log.cleared, log.closes];
    """)
    assert found == [[7], 0]
