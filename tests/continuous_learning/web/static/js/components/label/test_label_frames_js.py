# ruff: noqa: E501 (lines of JavaScript)
import json
import subprocess

from tests.continuous_learning.web.page_helpers import NODE, needs_node

from continuous_learning.web.pages import STATIC_DIR

GLOBALS = """
globalThis.window = globalThis;
globalThis.localStorage = { getItem: () => null, setItem() {} };
const node = (tag) => ({
  tag, children: [], attributes: {}, dataset: {}, handlers: {}, textContent: "", hidden: false,
  setAttribute(name, value) {
    this.attributes[name] = value;
    if (name === "hidden") { this.hidden = true; }
    if (name.startsWith("data-")) { this.dataset[name.slice(5).replace(/-(.)/g, (_, c) => c.toUpperCase())] = value; }
  },
  append(...items) { this.children.push(...items); },
  replaceChildren(...items) { this.children = items; },
  addEventListener(name, fn) { this.handlers[name] = fn; },
  closest() { return this.attributes.class === "frame-ruler-cell" ? this : null; },
  set className(value) { this.attributes.class = value; },
});
globalThis.document = { documentElement: { lang: "en" }, addEventListener() {}, querySelector: () => null, createElement: node };
"""


def run(body):
    url = STATIC_DIR.joinpath("js", "components", "label", "label-frames.js").as_uri()
    script = f'{GLOBALS}\nconst m = await import("{url}");\n{body}'
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


@needs_node
def test_the_frames_come_in_the_order_of_the_frames_and_the_marks_share_long_runs():
    result = run("""
const items = [
  { id: "c", video: { id: "v", frame: 20 }, status: "complete" },
  { id: "a", video: { id: "v", frame: 0 }, label: { class_id: "c001" } },
  { id: "photo", video: null },
  { id: "b", video: { id: "v", frame: 10 }, label: null },
];
const frames = m.framesOf(items);
const many = Array.from({ length: 10 }, (_, i) => ({ id: `f${i}`, labeled: i < 3 }));
console.log(JSON.stringify({
  ids: frames.map((f) => f.id),
  labeled: frames.map((f) => f.labeled),
  cells: m.frameCells(frames, "b"),
  shared: m.frameCells(many, "f9", 4),
  next: m.neighbour(frames, "a", 1)?.id, before: m.neighbour(frames, "a", -1), gone: m.neighbour(frames, "x", 1),
  noObject: m.isLabeled({ status: "no_object" }), inProgress: m.isLabeled({ status: "in_progress" }),
}));
""")
    assert result["ids"] == ["a", "b", "c"]  # an image that is not a frame is never on the ruler
    assert result["labeled"] == [True, False, True]  # a class, or the objects marked complete
    assert [(cell["from"], cell["state"], cell["current"]) for cell in result["cells"]] == [
        (0, "done", False),
        (1, "todo", True),
        (2, "done", False),
    ]
    assert [(cell["from"], cell["state"]) for cell in result["shared"]] == [
        (0, "done"),
        (2, "some"),
        (5, "todo"),
        (7, "todo"),
    ]
    assert result["shared"][-1]["current"] is True
    assert (result["next"], result["before"], result["gone"]) == ("b", None, None)
    assert (result["noObject"], result["inProgress"]) == (True, False)


@needs_node
def test_the_ruler_shows_only_for_a_frame_and_the_keys_and_a_click_open_the_neighbour():
    result = run("""
const frames = [0, 5, 9].map((frame) => ({ id: `f${frame}`, video: { id: "v", frame, time: frame / 2 }, label: null }));
const asked = [];
const opened = [];
globalThis.fetch = async (path) => {
  asked.push(String(path));
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ items: frames, total: 3 }) };
};
const loaded = [...frames];
const queue = {
  path: (offset, limit, around) => `/api/projects/p/images?offset=${offset}&limit=${limit}${around ? `&around=${around}` : ""}&state=all`,
  indexOfId: (id) => loaded.findIndex((image) => image.id === id),
  itemAt: (index) => loaded[index] ?? null,
  openId: async (id) => { opened.push(id); return true; },
  watch: (listener) => watchers.push(listener),
  current: () => frames[1],
};
const watchers = [];
const ruler = m.createFrameRuler(queue, new AbortController().signal);
ruler.show({ id: "photo", video: null });
const photo = { hidden: ruler.element.hidden, active: ruler.active() };
ruler.show(frames[1]);
await new Promise((done) => setTimeout(done, 10));
const [text, track] = ruler.element.children;
const shown = { hidden: ruler.element.hidden, active: ruler.active(), text: text.textContent, cells: track.children.length,
  current: track.children.map((cell) => cell.dataset.current ?? null) };
await ruler.step(1);
await ruler.step(-1);
track.handlers.click({ target: track.children[2] });
loaded[1] = { ...frames[1], label: { class_id: "c001" } };
ruler.show(frames[2]);
const kept = asked.length;
const marks = track.children.map((cell) => cell.dataset.state);
loaded[0] = { ...frames[0], status: "complete" };
watchers.forEach((listener) => listener("f0"));
const watched = track.children[0].dataset.state;
loaded.splice(2, 1);
ruler.show(frames[1]);
const again = asked.length;
await new Promise((done) => setTimeout(done, 10));
const before = asked.length;
ruler.mark("f0");
const marked = track.children.map((cell) => cell.dataset.marked ?? null);
const extra = { tag: "span" };
ruler.append(extra);
ruler.reread();
await new Promise((done) => setTimeout(done, 10));
const tools = { video: ruler.video(), marked, appended: ruler.element.children.at(-1) === extra, reread: asked.length - before };
console.log(JSON.stringify({ photo, shown, opened, asked, kept, marks, watched, again, tools }));
""")
    assert result["photo"] == {"hidden": True, "active": False}
    assert result["shown"]["hidden"] is False and result["shown"]["active"] is True
    assert (
        result["shown"]["text"] == "ui.data.video.frame · ui.label.frames.place"
    )  # the frame, then its place
    assert result["shown"]["cells"] == 3 and result["shown"]["current"] == [None, "true", None]
    assert result["opened"] == ["f9", "f0", "f9"]  # `.`, `,`, then a click on the last mark
    assert (
        result["asked"][0].endswith("&state=all&video=v")
        and "offset=250&limit=500&around=f5" in result["asked"][0]
    )
    assert result["kept"] == 1  # a frame of the same list already held reads nothing again
    assert result["marks"] == ["todo", "done", "todo"]  # the label given to the frame left shows on its mark
    assert result["watched"] == "done"  # marked complete while on screen: its mark fills at once
    assert result["again"] == 2  # a frame a label took out of the list: the frames are read again
    assert result["tools"] == {"video": "v", "marked": ["true", None, None], "appended": True, "reread": 1}
