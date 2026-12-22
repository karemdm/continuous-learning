import json
import subprocess

from tests.continuous_learning.web.page_helpers import NODE, needs_node

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_the_position_field_opens_a_typed_image_and_puts_the_position_back():
    url = STATIC_DIR.joinpath("js", "components", "label", "label-goto.js").as_uri()
    script = f"""
globalThis.window = globalThis;
globalThis.document = {{ activeElement: null, documentElement: {{ lang: "en" }}, addEventListener() {{}}, querySelector: () => null }};
globalThis.localStorage = {{ getItem: () => null, setItem() {{}} }};
const {{ typedIndex, paintGoto, wireGoto }} = await import("{url}");
const made = {{}};
const element = (id) => (made[id] ??= {{ id, value: "", disabled: false, textContent: "", dataset: {{}}, style: {{ setProperty(k, v) {{ this[k] = v; }} }}, handlers: {{}}, addEventListener(name, fn) {{ this.handlers[name] = fn; }}, select() {{}}, blur() {{ this.blurred = (this.blurred ?? 0) + 1; }} }});
const find = (selector) => element(selector.slice(1));
let current = 2;
const jumps = [];
const queue = {{ index: () => current, goTo: async (index) => {{ jumps.push(index === Infinity ? "end" : index); current = Math.min(index, 14); return true; }} }};
wireGoto(find, queue);
paintGoto(find, 2, 15);
const shown = {{ value: made["label-goto"].value, total: made["label-goto-total"].textContent, first: made["label-first"].disabled, last: made["label-last"].disabled }};
const field = made["label-goto"];
const key = (name) => field.handlers.keydown({{ key: name, preventDefault() {{}}, stopPropagation() {{}} }});
field.value = "9"; field.handlers.input();
paintGoto(find, 2, 15);
const kept = field.value;
key("Enter");
await Promise.resolve(); await Promise.resolve();
const opened = field.value;
const handedBack = field.blurred === 1;
field.value = "x7"; field.handlers.input(); key("Enter");
field.value = "40"; field.handlers.input(); key("Escape");
const escaped = field.value;
made["label-first"].handlers.click(); made["label-last"].handlers.click();
paintGoto(find, 14, 15);
console.log(JSON.stringify({{ shown, kept, opened, handedBack, escaped, jumps, lastOff: made["label-last"].disabled, parsed: [typedIndex(" 3 "), typedIndex("0"), typedIndex("2.5"), typedIndex("")] }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["shown"] == {"value": "3", "total": "15", "first": False, "last": False}
    assert result["kept"] == "9"  # a number being typed is never painted over
    assert result["opened"] == "9" and result["escaped"] == "9"
    assert result["handedBack"] is True  # after Enter the keys label the image, never type into the field
    assert result["jumps"] == [8, 0, "end"]  # letters open nothing; First and Last
    assert result["lastOff"] is True
    assert result["parsed"] == [2, None, None, None]
