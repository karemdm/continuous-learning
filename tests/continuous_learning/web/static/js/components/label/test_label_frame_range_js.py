# ruff: noqa: E501 (lines of JavaScript)
import json
import subprocess

from tests.continuous_learning.web.page_helpers import NODE, needs_node

from continuous_learning.web.pages import STATIC_DIR

GLOBALS = """
globalThis.window = globalThis;
globalThis.localStorage = { getItem: () => null, setItem() {} };
const node = (tag) => ({
  tag, children: [], attributes: {}, dataset: {}, handlers: {}, textContent: "", hidden: false, disabled: false,
  setAttribute(name, value) { this.attributes[name] = value; },
  append(...items) { this.children.push(...items); },
  replaceChildren(...items) { this.children = items; },
  addEventListener(name, fn) { this.handlers[name] = fn; },
  set className(value) { this.attributes.class = value; },
});
globalThis.document = { documentElement: { lang: "en" }, addEventListener() {}, querySelector: () => null, createElement: node };
"""


def run(body):
    url = STATIC_DIR.joinpath("js", "components", "label", "label-frame-range.js").as_uri()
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
def test_a_range_takes_the_only_class_of_a_frame_and_says_what_it_did():
    result = run("""
console.log(JSON.stringify({
  one: m.rangeClass({ label: { class_id: "c001" } }),
  listed: m.rangeClass({ label: { classes: ["c002"] } }),
  several: m.rangeClass({ label: { classes: ["c001", "c002"] } }),
  none: m.rangeClass({ label: null }),
  ends: m.rangeEnds({ frame: 40 }, { frame: 10 }),
  all: m.rangeReport({ updated: ["a", "b"], failed: [], measure: 0, labeled: 0 }, "cat"),
  kept: m.rangeReport({ updated: [], failed: [{}], measure: 1, labeled: 2 }, "cat"),
}));
""")
    assert [result[key] for key in ("one", "listed", "several", "none")] == ["c001", "c002", None, None]
    assert result["ends"] == {"from": 10, "to": 40}  # the ends in the order of the video
    assert result["all"] == "ui.label.range.done"
    assert result["kept"] == "ui.label.range.done ui.label.range.kept ui.label.range.failed"


@needs_node
def test_the_start_marks_its_frame_and_the_range_shows_from_another_frame_with_a_class():
    result = run("""
const marks = [];
const queue = { watch() {}, current: () => null };
const ruler = { appended: null, append(item) { this.appended = item; }, mark: (id) => marks.push(id) };
const range = m.createFrameRange({ ruler, queue, projectId: "p", type: "classification", nameOf: (id) => id, onDone() {} });
const [start, apply] = ruler.appended.children;
const frame = (id, number, label = null) => ({ id, video: { id: "v", frame: number }, label });
const seen = [];
const look = () => seen.push({ start: start.textContent, pressed: start.attributes["aria-pressed"], apply: apply.hidden });
range.show({ id: "photo", video: null });
const photo = ruler.appended.hidden;
range.show(frame("a", 2));
look();
start.handlers.click();
look();
range.show(frame("b", 7, { class_id: "c001" }));
look();
const text = apply.textContent;
range.show(frame("c", 9));
look();
range.show({ id: "other", video: { id: "w", frame: 0 }, label: { class_id: "c001" } });
look();
console.log(JSON.stringify({ photo, seen, text, marks }));
""")
    assert result["photo"] is True  # nothing for an image that is not a frame
    assert [(look["start"], look["apply"]) for look in result["seen"]] == [
        ("ui.label.range.start", True),
        ("ui.label.range.cancel", True),  # on the start frame the same button cancels
        ("ui.label.range.move", False),  # another frame with a class gives it to the range
        ("ui.label.range.move", True),  # a frame without a class has nothing to give
        ("ui.label.range.start", True),  # another video drops the start
    ]
    assert result["seen"][1]["pressed"] == "true"
    assert result["text"] == "ui.label.range.apply"
    assert result["marks"] == [None, "a", None]  # marked on the strip, and unmarked with the other video


@needs_node
def test_the_range_shows_as_soon_as_the_frame_on_screen_gets_its_class():
    result = run("""
let listener = null;
let current = null;
const queue = { watch: (fn) => { listener = fn; }, current: () => current };
const ruler = { appended: null, append(item) { this.appended = item; }, mark() {} };
const range = m.createFrameRange({ ruler, queue, projectId: "p", type: "classification", nameOf: (id) => id, onDone() {} });
const [start, apply] = ruler.appended.children;
range.show({ id: "a", video: { id: "v", frame: 2 }, label: { class_id: "c001" } });
start.handlers.click();
current = { id: "z", video: { id: "v", frame: 9 }, label: null };
range.show(current);
const before = apply.hidden;
current = { id: "z", video: { id: "v", frame: 9 }, label: { class_id: "c001" } };
listener("z");
const after = apply.hidden;
listener("other");
console.log(JSON.stringify({ before, after }));
""")
    assert result == {
        "before": True,
        "after": False,
    }  # the last frame of the list, labeled without another opening
