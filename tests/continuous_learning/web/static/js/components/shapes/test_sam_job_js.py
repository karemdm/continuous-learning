# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "shapes", "sam-job.js")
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
def test_prepare_does_nothing_while_the_tool_is_not_active_or_there_is_no_image():
    found = run("""
    const idle = await build({}, "select");
    idle.imageId = "i1";
    await mod.prepare(idle, false);
    const none = await build();
    await mod.prepare(none, false);
    return [log.prepares.length, idle.status, none.status];
    """)
    assert found == [0, "idle", "idle"]


@needs_node
def test_prepare_asks_for_the_image_and_the_next_one_and_marks_both_ready():
    found = run("""
    const s = await build();
    s.imageId = "i1"; s.nextId = "i2"; s.engine = "mobilesam";
    await mod.prepare(s, false);
    return { calls: log.prepares, status: s.status, ready: [...s.ready], seconds: s.seconds, job: s.job,
      next: log.next };
    """)
    assert found == {
        "calls": [{"ids": ["i1", "i2"], "consent": False, "engine": "mobilesam"}],
        "status": "ready",
        "ready": ["i1", "i2"],
        "seconds": 3,
        "job": None,
        "next": [True],
    }


@needs_node
def test_prepare_decodes_the_prompts_at_once_when_the_image_turns_ready():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.points = [{ point: [0.5, 0.5], positive: true }];
    await mod.prepare(s, false);
    await settle();
    return [log.decodes.length, s.candidates.length];
    """)
    assert found == [1, 1]


@needs_node
def test_prepare_skips_the_request_for_an_image_already_ready_and_the_next_one_already_cached():
    found = run("""
    const s = ready(await build());
    await mod.prepare(s, false);
    const first = log.prepares.length;
    s.status = "idle"; s.ready.clear(); s.ready.add("i2"); s.nextId = "i2";
    await mod.prepare(s, false);
    return [first, log.prepares[0].ids, s.status];
    """)
    assert found == [0, ["i1"], "ready"]


@needs_node
def test_prepare_waits_for_a_running_job_and_polls_it_every_poll_interval():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => ({ ready: { i1: false }, job: jobOut({ id: "j1", ahead: 2 }) });
    await mod.prepare(s, false);
    return { status: s.status, job: [s.job.id, s.job.ahead], timer: log.timers.at(-1).ms, pill: s.pill.hidden,
      text: s.pillText.textContent, runs: s.pillRuns.hidden };
    """)
    assert found == {
        "status": "preparing",
        "job": ["j1", 2],
        "timer": 700,
        "pill": False,
        "text": "ui.sam.preparing.waiting",
        "runs": False,
    }


@needs_node
def test_a_poll_of_a_waiting_job_updates_its_place_and_asks_again_later():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => ({ ready: { i1: false }, job: jobOut({ id: "j1", ahead: 2 }) });
    s.service.job = async (id) => jobOut({ id, state: "queued", ahead: 1 });
    await mod.prepare(s, false);
    log.timers.at(-1).fn();
    await settle();
    return [s.job.ahead, s.status, log.timers.length];
    """)
    assert found == [1, "preparing", 2]


@needs_node
def test_a_finished_job_prepares_the_image_again_and_turns_it_ready():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    let calls = 0;
    s.service.prepare = async () => {
      calls += 1;
      return calls === 1 ? { ready: { i1: false }, job: jobOut({ id: "j1" }) } : { ready: { i1: true } };
    };
    await mod.prepare(s, false);
    log.timers.at(-1).fn();
    await settle();
    return [calls, s.status, s.job, [...s.ready]];
    """)
    assert found == [2, "ready", None, ["i1"]]


@needs_node
def test_a_failed_job_shows_the_failure_and_a_cancelled_one_goes_back_to_idle():
    found = run("""
    const out = [];
    for (const ended of [{ state: "failed" }, { state: "cancelled" }, { state: "failed", error_code: "interrupted" }]) {
      const s = await build();
      s.imageId = "i1";
      s.service.prepare = async () => ({ ready: { i1: false }, job: jobOut({ id: "j1" }) });
      s.service.job = async () => jobOut(ended);
      await mod.prepare(s, false);
      log.timers.at(-1).fn();
      await settle();
      out.push([s.status, s.failure, s.job]);
    }
    return out;
    """)
    assert found == [
        ["failed", "ui.sam.failed", None],
        ["idle", None, None],
        ["failed", "ui.sam.failed", None],
    ]


@needs_node
def test_a_poll_that_cannot_reach_the_server_fails_with_the_text_of_the_error():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => ({ ready: { i1: false }, job: jobOut({ id: "j1" }) });
    s.service.job = async () => { throw Object.assign(new Error("Gone"), { code: "boom" }); };
    await mod.prepare(s, false);
    log.timers.at(-1).fn();
    await settle();
    return [s.status, s.failure, s.job];
    """)
    assert found == ["failed", "ui.sam.failed Gone", None]


@needs_node
def test_a_poll_for_an_image_that_left_the_screen_does_nothing():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => ({ ready: { i1: false }, job: jobOut({ id: "j1" }) });
    let asked = 0;
    s.service.job = async () => { asked += 1; return jobOut({ state: "done" }); };
    await mod.prepare(s, false);
    s.imageId = "i9";
    log.timers.at(-1).fn();
    await settle();
    return asked;
    """)
    assert found == 0


@needs_node
def test_prepare_fails_with_a_plain_text_for_an_error_without_a_code():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => { throw new Error("offline"); };
    await mod.prepare(s, false);
    return [s.status, s.failure, s.job];
    """)
    assert found == ["failed", "ui.sam.failed", None]


@needs_node
def test_prepare_asks_again_with_consent_when_the_person_agrees_to_the_download():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    let consented = 0;
    s.service.prepare = async (ids, consent) => {
      log.prepares.push({ consent });
      if (!consent) { throw Object.assign(new Error("weights"), { code: "weights_consent_required" }); }
      return { ready: { i1: true } };
    };
    let asking = null;
    s.service.consent = async () => { consented += 1; asking = s.status; return true; };
    await mod.prepare(s, false);
    await settle();
    return [log.prepares.map((call) => call.consent), consented, s.status, asking];
    """)
    assert found == [[False, True], 1, "ready", "idle"]  # no "Computing the image" behind the question


@needs_node
def test_prepare_fails_when_the_person_refuses_the_download():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => {
      throw Object.assign(new Error("weights"), { code: "weights_consent_required" });
    };
    await mod.prepare(s, false);
    return [s.status, s.failure];
    """)
    assert found == ["failed", "ui.sam.failed weights"]


@needs_node
def test_an_answer_for_an_image_that_left_the_screen_is_dropped():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    let release;
    s.service.prepare = () => new Promise((done) => { release = done; });
    const waiting = mod.prepare(s, false);
    s.imageId = "i2";
    release({ ready: { i1: true }, encode_seconds: 9 });
    await waiting;
    return [[...s.ready], s.seconds];
    """)
    assert found == [[], None]


@needs_node
def test_the_job_queued_for_an_image_that_left_the_screen_is_stopped():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    const answers = [];
    s.service.prepare = () => new Promise((done) => { answers.push(done); });
    const first = mod.prepare(s, false);
    s.imageId = "i2";
    answers[0]({ ready: { i1: false }, job: jobOut({ id: "j1", state: "queued", params: { images: "i1" } }) });
    await first;
    const second = mod.prepare(s, false);
    s.imageId = "i3";
    answers[1]({ ready: { i2: false }, job: jobOut({ id: "j2", state: "queued", params: { images: "i2,i3" } }) });
    await second;
    return [log.cancels, s.job];
    """)
    assert found == [["j1"], None]


@needs_node
def test_cancel_job_stops_the_encoder_and_goes_back_to_idle_keeping_the_points():
    found = run("""
    const s = await build();
    s.imageId = "i1";
    s.status = "preparing";
    s.job = jobOut({ id: "j7" });
    s.points = [{ point: [0.1, 0.1], positive: true }];
    await mod.cancelJob(s);
    return [log.cancels, s.status, s.job, s.points.length, log.cleared.length > 0];
    """)
    assert found == [["j7"], "idle", None, 1, True]


@needs_node
def test_cancel_job_without_a_job_asks_nothing_of_the_server():
    found = run("""
    const s = await build();
    s.status = "preparing";
    await mod.cancelJob(s);
    return [log.cancels, s.status];
    """)
    assert found == [[], "idle"]


@needs_node
def test_decode_without_a_prompt_or_a_ready_image_clears_the_candidates():
    found = run("""
    const waiting = await build();
    waiting.points = [{ point: [0.1, 0.1], positive: true }];
    waiting.candidates = [{ area: 0.1 }];
    await mod.decode(waiting);
    const bare = ready(await build());
    bare.candidates = [{ area: 0.1 }];
    await mod.decode(bare);
    return [log.decodes.length, waiting.candidates, bare.candidates];
    """)
    assert found == [0, [], []]


@needs_node
def test_decode_sends_the_prompts_and_keeps_the_candidates_with_the_best_chosen():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.25, 0.5], positive: true }];
    s.service.decode = async (body) => {
      log.decodes.push(body);
      return { candidates: [{ area: 0.1, png: "A1" }, { area: 0.3, png: "A2" }, { area: 0.6, png: "A3" }],
        best: 1 };
    };
    await mod.decode(s);
    return { body: log.decodes[0], count: s.candidates.length, areas: s.candidates.map((c) => c.area),
      best: s.best, chosen: s.chosen, slow: s.slow, decoded: s.decoded, failure: s.failure,
      popover: s.popover.hidden };
    """)
    assert found == {
        "body": {"image_id": "i1", "component": "sam21", "points": [[0.25, 0.5, 1]]},
        "count": 3,
        "areas": [0.1, 0.3, 0.6],
        "best": 1,
        "chosen": 1,
        "slow": False,
        "decoded": True,
        "failure": None,
        "popover": False,
    }


@needs_node
def test_decode_chooses_the_last_candidate_when_the_server_names_no_best():
    found = run("""
    const s = ready(await build());
    s.box = [0, 0, 0.5, 0.5];
    s.service.decode = async () => ({ candidates: [{ area: 0.1, png: "A1" }, { area: 0.3, png: "A2" }] });
    await mod.decode(s);
    return [s.best, s.chosen, log.decodes.length];
    """)
    assert found == [None, 1, 0]


@needs_node
def test_decode_drops_a_candidate_whose_picture_cannot_be_read():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: false }];
    s.service.decode = async () => ({ candidates: [{ area: 0.1, png: "BAD" }, { area: 0.2, png: "OK" }],
      best: 0 });
    await mod.decode(s);
    return [s.candidates.map((item) => item.area), s.chosen];
    """)
    assert found == [[0.2], 0]


@needs_node
def test_decode_says_it_is_slow_after_the_slow_interval_until_the_answer_comes():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    let release;
    s.service.decode = () => new Promise((done) => { release = done; });
    const waiting = mod.decode(s);
    const wait = log.timers.at(-1);
    wait.fn();
    const during = [wait.ms, s.slow, s.strip.textContent, s.strip.hidden];
    release({ candidates: [{ area: 0.1, png: "AA" }], best: 0 });
    await waiting;
    return [during, s.slow, s.strip.textContent];
    """)
    assert found == [[600, True, "ui.sam.decoding_first", False], False, ""]


@needs_node
def test_decode_drops_the_answer_of_an_older_request():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const releases = [];
    s.service.decode = () => new Promise((done) => { releases.push(done); });
    const first = mod.decode(s);
    const second = mod.decode(s);
    releases[1]({ candidates: [{ area: 0.5, png: "NEW" }], best: 0 });
    await second;
    releases[0]({ candidates: [{ area: 0.1, png: "OLD" }], best: 0 });
    await first;
    return s.candidates.map((item) => item.png);
    """)
    assert found == ["NEW"]


@needs_node
def test_decode_prepares_again_when_the_server_lost_the_encoding():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    let calls = 0;
    s.service.decode = async () => {
      calls += 1;
      if (calls === 1) { throw Object.assign(new Error("lost"), { code: "sam_not_prepared" }); }
      return { candidates: [{ area: 0.1, png: "AA" }], best: 0 };
    };
    await mod.decode(s);
    await settle();
    return [log.prepares.length, calls, s.ready.has("i1"), s.candidates.length];
    """)
    assert found == [1, 2, True, 1]


@needs_node
def test_decode_failure_shows_the_error_and_clears_the_candidates():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.candidates = [{ area: 0.1 }];
    s.service.decode = async () => { throw Object.assign(new Error("Too big"), { code: "oops" }); };
    await mod.decode(s);
    return [s.failure, s.candidates, s.slow, s.strip.textContent, s.strip.classList.contains("is-error")];
    """)
    assert found == ["ui.sam.decode_failed Too big", [], False, "ui.sam.decode_failed Too big", True]


@needs_node
def test_clear_prompts_forgets_points_box_candidates_and_the_gesture():
    found = run("""
    const s = ready(await build());
    s.points = [{ point: [0.5, 0.5], positive: true }];
    s.box = [0, 0, 1, 1]; s.candidates = [{ area: 0.1 }]; s.best = 0; s.chosen = 2;
    s.negative = true; s.gesture = { id: 1 }; s.slow = true; s.failure = "x"; s.asked = 4;
    mod.clearPrompts(s);
    return [s.points, s.box, s.candidates, s.best, s.chosen, s.negative, s.gesture, s.slow, s.failure,
      s.asked];
    """)
    assert found == [[], None, [], None, 0, False, None, False, None, 5]


@needs_node
def test_clear_prompts_keeps_the_failure_of_an_image_that_is_not_ready():
    found = run("""
    const s = await build();
    s.status = "failed"; s.failure = "broken";
    mod.clearPrompts(s);
    return s.failure;
    """)
    assert found == "broken"


@needs_node
def test_discard_drops_the_prompts_and_says_so_only_when_there_was_something():
    found = run("""
    const s = ready(await build());
    const nothing = mod.discard(s);
    s.points = [{ point: [0.5, 0.5], positive: true }];
    const something = mod.discard(s);
    s.gesture = { id: 1 };
    const gesture = mod.discard(s);
    return [nothing, something, gesture, s.points, log.say];
    """)
    assert found == [False, True, True, [], ["ui.sam.discarded", "ui.sam.discarded"]]


@needs_node
def test_add_prompt_appends_a_point_or_replaces_the_box_and_decodes():
    found = run("""
    const s = ready(await build());
    mod.addPrompt(s, { point: [0.1, 0.2], positive: true });
    mod.addPrompt(s, { point: [0.3, 0.4], positive: false });
    mod.addPrompt(s, { box: [0, 0, 0.5, 0.5] });
    mod.addPrompt(s, { box: [0.1, 0.1, 0.9, 0.9] });
    await settle();
    return [s.points.map((item) => item.point), s.box, log.decodes.length, s.markers.children.length];
    """)
    assert found == [[[0.1, 0.2], [0.3, 0.4]], [0.1, 0.1, 0.9, 0.9], 4, 2]


@needs_node
def test_add_prompt_prepares_an_image_that_is_idle_or_failed():
    found = run("""
    const idle = await build();
    idle.imageId = "i1";
    mod.addPrompt(idle, { point: [0.5, 0.5], positive: true });
    const failed = await build();
    failed.imageId = "i2"; failed.status = "failed";
    mod.addPrompt(failed, { point: [0.5, 0.5], positive: true });
    await settle();
    return [log.prepares.map((call) => call.ids[0]), idle.status, failed.status];
    """)
    assert found == [["i1", "i2"], "ready", "ready"]


@needs_node
def test_add_prompt_adds_nothing_while_the_network_is_not_installed():
    found = run("""
    const s = ready(await build());
    s.status = "missing";
    mod.addPrompt(s, { point: [0.1, 0.2], positive: true });
    mod.addPrompt(s, { box: [0, 0, 0.5, 0.5] });
    return [s.points.length, s.box, s.markers.children.length, log.decodes.length];
    """)
    assert found == [0, None, 0, 0]


@needs_node
def test_a_missing_component_is_named_with_its_install_button_and_no_try_again():
    found = run("""
    const answer = (body) => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => body });
    globalThis.fetch = async (url) => answer(url === "/api/envs"
      ? { ml: { kind: "managed", extras: [], components: [] } }
      : { families: [{ id: "int-sam21", name: { en: "Click" }, extra: "sam", status: "needs_extra", can_install: true,
          missing: ["sam2"], licence: { code: "Apache-2.0" } }] });
    const s = await build();
    s.imageId = "i1";
    s.service.prepare = async () => {
      throw Object.assign(new Error("missing"), { code: "component_not_installed", params: { extra: "sam" } });
    };
    await mod.prepare(s, false);
    for (let n = 0; n < 6; n += 1) await settle();
    return { status: s.status, failure: s.failure, retry: s.retryButton.hidden, slot: s.installSlot.hidden,
      install: s.installSlot.querySelectorAll(".install-box button").length > 0 };
    """)
    assert found == {
        "status": "missing",
        "failure": "ui.sam.needs_component",
        "retry": True,
        "slot": False,
        "install": True,
    }
