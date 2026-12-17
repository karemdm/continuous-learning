import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-keep.js")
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
def test_accept_keeps_the_chosen_candidate_as_a_mask_of_the_current_class():
    found = run("""
    const s = ready(await build({ shapes: () => [{ id: "old" }] }));
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(2, 4, 10, 5) }];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const kept = mod.accept(s);
    const commit = log.commits[0];
    const made = commit.list[1];
    return { kept, kind: commit.kind, select: commit.select, ids: commit.list.map((item) => item.id),
      shape: [made.kind, made.class_id, made.source, made.bbox, made.area, made.bits.count],
      points: s.points, candidates: s.candidates, say: log.say };
    """)
    assert found == {
        "kept": True,
        "kind": "mask",
        "select": "m1",
        "ids": ["old", "m1"],
        "shape": ["mask", "c1", "human", [0.02, 0.04, 0.1, 0.05], 0.005, 50],
        "points": [],
        "candidates": [],
        "say": ["ui.sam.accepted"],
    }


@needs_node
def test_accept_keeps_the_candidate_the_person_chose_among_several():
    found = run("""
    const s = ready(await build());
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 2, 2) }, { area: 0.3, bits: bitsOf(0, 0, 6, 6) }];
    s.chosen = 1;
    mod.accept(s);
    return log.commits[0].list[0].bits.count;
    """)
    assert found == 36


@needs_node
def test_accept_does_nothing_without_a_candidate_or_while_the_candidate_has_no_bits():
    found = run("""
    const bare = ready(await build());
    const none = mod.accept(bare);
    const empty = ready(await build());
    empty.candidates = [{ area: 0.1, bits: null }];
    const noBits = mod.accept(empty);
    return [none, noBits, log.commits.length, log.say];
    """)
    assert found == [False, False, 0, []]


@needs_node
def test_accept_asks_for_a_class_when_there_is_none():
    found = run("""
    const s = ready(await build({ currentClass: () => null }));
    s.candidates = [{ area: 0.1, bits: bitsOf(0, 0, 3, 3) }];
    const kept = mod.accept(s);
    return [kept, log.say, log.commits.length, s.candidates.length];
    """)
    assert found == [False, ["ui.sam.no_class"], 0, 1]


@needs_node
def test_accept_as_polygon_asks_the_server_for_the_outline_and_adds_the_polygons():
    found = run("""
    const s = ready(await build({ shapes: () => [{ id: "old" }], newId: () => "p1" }));
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const kept = mod.accept(s);
    const during = [s.tracing, s.acceptButton.disabled, log.commits.length];
    await settle();
    const commit = log.commits[0];
    const made = commit.list[1];
    return { kept, during, outline: log.outlines, tracing: s.tracing, kind: commit.kind,
      select: commit.select, ids: commit.list.map((item) => item.id),
      shape: [made.kind, made.class_id, made.source, made.points.length],
      points: s.points, say: log.say };
    """)
    assert found == {
        "kept": True,
        "during": [True, True, 0],
        "outline": [{"image_id": "i1", "png": "PNG"}],
        "tracing": False,
        "kind": "polygon",
        "select": "p1",
        "ids": ["old", "p1"],
        "shape": ["polygon", "c1", "human", 4],
        "points": [],
        "say": ["ui.sam.accepted_polygon"],
    }


@needs_node
def test_accept_as_polygon_adds_one_object_per_part_with_its_own_id():
    found = run("""
    const s = ready(await build({ newId: () => "o3" }));
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    s.service.outline = async () => ({ polygons: [SQUARE, SQUARE] });
    mod.accept(s);
    await settle();
    const commit = log.commits[0];
    return [commit.list.map((item) => item.id), commit.select];
    """)
    assert found == [["o3", "o4"], "o3"]


@needs_node
def test_a_second_accept_while_the_outline_is_asked_does_nothing():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    mod.accept(s);
    const again = mod.accept(s);
    await settle();
    return [again, log.outlines.length, log.commits.length];
    """)
    assert found == [False, 1, 1]


@needs_node
def test_a_failed_outline_says_so_and_keeps_the_candidate():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    s.service.outline = async () => { throw Object.assign(new Error("Busy"), { code: "busy" }); };
    mod.accept(s);
    await settle();
    return [s.failure, s.tracing, s.candidates.length, log.commits.length, s.strip.textContent];
    """)
    assert found == ["ui.sam.outline_failed Busy", False, 1, 0, "ui.sam.outline_failed Busy"]


@needs_node
def test_an_outline_error_without_a_code_gives_the_plain_failure_text():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    s.service.outline = async () => { throw new Error("offline"); };
    mod.accept(s);
    await settle();
    return s.failure;
    """)
    assert found == "ui.sam.outline_failed"


@needs_node
def test_an_outline_without_polygons_is_a_failure_and_the_candidate_stays():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    s.service.outline = async () => ({ polygons: [] });
    mod.accept(s);
    await settle();
    return [s.failure, s.candidates.length, log.commits.length, s.tracing];
    """)
    assert found == ["ui.sam.outline_failed", 1, 0, False]


@needs_node
def test_an_outline_that_arrives_after_the_image_changed_is_dropped():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    let release;
    s.service.outline = () => new Promise((done) => { release = done; });
    mod.accept(s);
    s.imageId = "i2";
    release({ polygons: [SQUARE] });
    await settle();
    return [log.commits.length, s.failure, s.tracing];
    """)
    assert found == [0, None, False]


@needs_node
def test_an_outline_that_arrives_after_new_prompts_were_decoded_is_dropped():
    found = run("""
    const s = ready(await build());
    s.keep = "polygon";
    s.candidates = [{ area: 0.1, png: "PNG", bits: bitsOf(0, 0, 3, 3) }];
    let release;
    s.service.outline = () => new Promise((done) => { release = done; });
    mod.accept(s);
    s.asked += 1;
    release({ polygons: [SQUARE] });
    await settle();
    return [log.commits.length, s.tracing];
    """)
    assert found == [0, False]
