import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-state.js")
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
def test_a_fresh_state_starts_on_select_with_no_image_prompt_or_candidate():
    found = run("""
    const host = makeHost();
    const s = mod.createState(host);
    return { tool: s.tool, image: s.imageId, next: s.nextId, status: s.status, job: s.job, points: s.points,
      box: s.box, candidates: s.candidates, chosen: s.chosen, best: s.best, negative: s.negative,
      tracing: s.tracing, gesture: s.gesture, asked: s.asked, slow: s.slow, decoded: s.decoded,
      failure: s.failure, ready: s.ready.size, engines: s.engines,
      same: [s.host === host, s.surface === host.surface, s.layer === host.layer,
        s.service === host.service] };
    """)
    assert found == {
        "tool": "select", "image": None, "next": None, "status": "idle", "job": None, "points": [],
        "box": None, "candidates": [], "chosen": 0, "best": None, "negative": False, "tracing": False,
        "gesture": None, "asked": 0, "slow": False, "decoded": False, "failure": None, "ready": 0,
        "engines": [], "same": [True, True, True, True],
    }  # fmt: skip


@needs_node
def test_a_fresh_state_uses_points_keeps_masks_and_the_default_engine():
    found = run("""
    const s = mod.createState(makeHost());
    return [s.mode, s.keep, s.engine];
    """)
    assert found == ["points", "mask", "sam21"]


@needs_node
def test_the_kept_settings_come_back_in_a_new_state():
    found = run("""
    const { writeSetting } = await import(URLS.store);
    writeSetting("sam_mode", "box");
    writeSetting("sam_keep", "polygon");
    writeSetting("sam_engine", "mobilesam");
    const s = mod.createState(makeHost());
    return [s.mode, s.keep, s.engine];
    """)
    assert found == ["box", "polygon", "mobilesam"]


@needs_node
def test_a_kept_mode_or_keep_that_is_not_known_falls_back_to_the_default():
    found = run("""
    const { writeSetting } = await import(URLS.store);
    writeSetting("sam_mode", "lasso");
    writeSetting("sam_keep", "svg");
    const s = mod.createState(makeHost());
    return [s.mode, s.keep];
    """)
    assert found == ["points", "mask"]


@needs_node
def test_two_states_do_not_share_their_collections():
    found = run("""
    const first = mod.createState(makeHost());
    const second = mod.createState(makeHost());
    first.points.push({ point: [0, 0], positive: true });
    first.ready.add("i1");
    first.candidates.push({ area: 1 });
    return [second.points.length, second.ready.size, second.candidates.length, first.ready === second.ready];
    """)
    assert found == [0, 0, 0, False]
