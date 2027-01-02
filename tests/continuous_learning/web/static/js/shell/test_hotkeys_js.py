import json
import subprocess

from tests.continuous_learning.web.page_helpers import NODE, needs_node, run_node

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_g_then_a_letter_goes_to_a_section_and_any_other_key_disarms_it():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, listHotkeys }} = await import("{url}");
const seen = [];
registerHotkey({{ after: "KeyG", codes: ["KeyD"], label: "g d", description: () => "Go to Data", handler: () => seen.push("data") }});
registerHotkey({{ codes: ["KeyX"], label: "x", description: () => "plain", handler: () => seen.push("x") }});
initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
press("KeyD");                       // d alone does nothing
press("KeyG"); press("KeyD");        // g then d goes
press("KeyG"); press("KeyX"); press("KeyD");  // g then another key: x runs, and d alone is idle again
press("KeyG", {{ ctrlKey: true }}); press("KeyD");  // Ctrl+G is not the first key
console.log(JSON.stringify({{ seen, listed: listHotkeys().map((item) => item.label) }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["data", "x"]
    assert result["listed"] == ["g d", "x"]


@needs_node
def test_a_page_key_with_the_same_letter_does_not_take_the_second_key_of_a_sequence():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, registerScopedHotkeys, listHotkeys }} = await import("{url}");
const seen = [];
registerHotkey({{ after: "KeyG", codes: ["KeyO"], label: "g o", description: () => "Overview", handler: () => seen.push("overview") }});
registerScopedHotkeys([{{ codes: ["KeyO"], label: "O", description: () => "Fill", handler: () => seen.push("fill") }}], new AbortController().signal);
initHotkeys();
const press = (code) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}} }});
press("KeyO");                  // O alone is the key of the page
press("KeyG"); press("KeyO");   // g then o is the sequence
console.log(JSON.stringify({{ seen, listed: listHotkeys().map((item) => item.label) }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["fill", "overview"]
    assert sorted(result["listed"]) == ["O", "g o"]


@needs_node
def test_a_page_letter_shortcut_does_not_swallow_the_g_sequences():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.window = globalThis;
globalThis.HTMLElement = class {{}};
class Field extends HTMLElement {{
  value = ""; closest() {{ return this; }} dispatchEvent() {{}}
}}
globalThis.HTMLInputElement = Field;
const field = new Field();
globalThis.Event = class {{}};
globalThis.document = {{ activeElement: null, addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, registerScopedHotkeys }} = await import("{url}");
const seen = [];
registerHotkey({{ after: "KeyG", codes: ["KeyM"], label: "g m", description: () => "Models", handler: () => seen.push("models") }});
const letter = (event) => event.key.length === 1;
registerScopedHotkeys([{{ match: letter, label: "A-Z", description: () => "type", handler: (event) => {{ seen.push("search:" + event.key); document.activeElement = field; field.value = event.key; }} }}], new AbortController().signal);
initHotkeys();
const press = (key, code) => {{
  const event = {{ code, key, target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{ this.defaultPrevented = true; }} }};
  listener(event);
}};
press("g", "KeyG"); press("m", "KeyM");   // the sequence wins over the letter
press("a", "KeyA");                        // a letter that starts no sequence searches at once
document.activeElement = null; field.value = "";
press("g", "KeyG"); press("a", "KeyA");   // g was the start of a class name: search "g", then "a" typed after it
const typed = field.value;
document.activeElement = null; field.value = "";
press("g", "KeyG");                        // alone: the search opens when the moment is over
const early = [...seen];
await new Promise((resolve) => setTimeout(resolve, 1700));
console.log(JSON.stringify({{ seen, early, typed, late: field.value }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["models", "search:a", "search:g", "search:g"]
    assert result["early"] == ["models", "search:a", "search:g"] and result["typed"] == "ga"
    assert result["late"] == "g"


@needs_node
def test_commands_with_an_id_reach_the_palette_and_keyless_ones_stay_out_of_the_shortcuts():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, registerScopedHotkeys, listHotkeys, listCommands }} = await import("{url}");
const seen = [];
registerHotkey({{ id: "palette.open", codes: ["KeyK"], mod: true, label: "Ctrl / K", description: () => "Palette", handler: () => seen.push("palette") }});
registerHotkey({{ id: "go.projects", label: "", description: () => "Go to Projects", handler: () => seen.push("projects") }});
registerHotkey({{ codes: ["KeyX"], label: "x", description: () => "plain", handler: () => seen.push("x") }});
registerScopedHotkeys([{{ id: "label.copy_previous", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => "Copy", handler: () => seen.push("copy") }}], new AbortController().signal);
initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
press("KeyK");                      // K alone is not the palette
press("KeyK", {{ ctrlKey: true }});   // Ctrl + K is
press("KeyK", {{ metaKey: true }});   // so is Command + K
const commands = listCommands();
commands.find((item) => item.id === "go.projects").run();
console.log(JSON.stringify({{ seen, ids: commands.map((item) => item.id), keys: commands.map((item) => item.keys), shortcuts: listHotkeys().map((item) => item.label) }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["palette", "palette", "projects"]
    assert result["ids"] == ["label.copy_previous", "palette.open", "go.projects"]
    assert result["keys"] == ["Shift + D", "Ctrl / K", ""]
    assert result["shortcuts"] == ["Shift + D", "Ctrl / K", "x"]


@needs_node
def test_the_palette_key_never_fires_in_a_text_field_or_with_a_dialog_open():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
class Field extends HTMLElement {{ closest() {{ return this; }} }}
let dialogOpen = false;
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => (dialogOpen ? {{}} : null) }};
const {{ initHotkeys, registerHotkey }} = await import("{url}");
const seen = [];
registerHotkey({{ id: "palette.open", codes: ["KeyK"], mod: true, label: "Ctrl / K", description: () => "Palette", handler: () => seen.push("palette") }});
initHotkeys();
const press = (target) => listener({{ code: "KeyK", key: "k", target, shiftKey: false, ctrlKey: true, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}} }});
press(new Field());      // in a text field: nothing
dialogOpen = true; press(null); dialogOpen = false;   // a dialog is open: nothing
press(null);             // on the page: the palette
console.log(JSON.stringify(seen));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    assert json.loads(done.stdout) == ["palette"]


@needs_node
def test_a_key_is_remapped_by_physical_key_with_conflicts_refused_and_reset_restoring_it():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
const saved = new Map();
globalThis.window = {{ localStorage: {{ getItem: (key) => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value) }} }};
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const hot = await import("{url}");
const seen = [];
hot.registerHotkey({{ id: "go.data", after: "KeyG", codes: ["KeyD"], label: "g d", description: () => "Data", handler: () => seen.push("data") }});
hot.registerHotkey({{ id: "go.models", after: "KeyG", codes: ["KeyM"], label: "g m", description: () => "Models", handler: () => seen.push("models") }});
hot.registerScopedHotkeys([{{ id: "label.copy", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => "Copy", handler: () => seen.push("copy") }}], new AbortController().signal);
hot.initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
const out = {{}};
out.conflict = hot.setKey("go.data", "KeyM");            // g m is Models: refused
out.reserved = hot.setKey("go.data", "Escape");          // reserved: nothing changes
out.free = hot.setKey("go.data", "KeyI");                // free: g i now goes to Data, at once
press("KeyG"); press("KeyI"); press("KeyG"); press("KeyD");   // the old key does nothing now
out.shiftFree = hot.findConflict("label.copy", "KeyD");  // Shift + D and plain "g d" never clash
hot.setKey("label.copy", "Quote");
press("Quote", {{ shiftKey: true }});
hot.setKey("label.copy", "F2", false);                   // the key as pressed: F2 alone, no Shift
press("F2");
out.unshifted = hot.listHotkeys().find((item) => item.label === "F2") !== undefined;
hot.setKey("label.copy", "Quote");
out.labels = hot.listHotkeys().map((item) => item.label);
out.stored = saved.get("cl.keymap");
hot.resetKeys("go.data");
press("KeyG"); press("KeyD");
out.afterReset = [...seen];
hot.resetKeys();
out.all = hot.listRemappable().map((item) => [item.id, item.keys, item.changed]);
console.log(JSON.stringify(out));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    out = json.loads(done.stdout)
    assert out["conflict"] == {"id": "go.models", "title": "Models", "page": False}
    assert out["reserved"] is None and out["free"] is None
    # a letter is refused, whatever Shift says, as the class search takes it
    assert out["shiftFree"]["id"] == "label.type"
    assert out["labels"] == ["Shift + '", "g i", "g m"]
    assert json.loads(out["stored"]) == {"go.data": "KeyI", "label.copy": "Quote"}
    assert out["unshifted"] is True
    assert out["afterReset"] == ["data", "copy", "copy", "data"]
    assert out["all"] == [
        ["go.data", "g d", False],
        ["go.models", "g m", False],
        ["label.copy", "Shift + D", False],
    ]


@needs_node
def test_a_remap_to_a_key_of_the_label_page_is_refused_with_the_name_of_that_command():
    script = f"""
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener() {{}}, querySelector: () => null }};
const {{ declareHotkeys, findConflict }} = await import("{(STATIC_DIR / "js" / "shell" / "hotkeys.js").as_uri()}");
const mine = (id, extra = {{}}) => ({{ id, codes: ["KeyQ"], label: "Q", description: () => id, ...extra }});
declareHotkeys([mine("go.seq", {{ after: "KeyG" }}), mine("go.a"), mine("go.shift", {{ shift: true }}), mine("go.mod", {{ mod: true }})]);
const named = (id, code) => findConflict(id, code)?.ids ?? null;
console.log(JSON.stringify({{
  sam: named("go.a", "KeyS"), digit: named("go.a", "Digit4"), pad: named("go.a", "Numpad4"), shift_digit: named("go.shift", "Digit1"),
  plain_digit_for_shift: named("go.shift", "Digit9"), undo: named("go.mod", "KeyZ"), letter: named("go.a", "KeyI"), shift_letter: named("go.shift", "KeyI"), mod_letter: named("go.mod", "KeyI"), free: named("go.a", "Quote"), sequence: findConflict("go.seq", "KeyI"), page: findConflict("go.a", "KeyS").page,
  shift_s_free: named("go.shift", "KeyS"),
}}));
"""  # noqa: E501 (JavaScript lines)
    assert run_node(script) == {
        "sam": ["label.type", "box.sam"],
        "digit": ["label.pick", "box.class"],
        "pad": ["label.pick", "box.class"],
        "shift_digit": ["label.recent", "box.flag_occluded"],
        "plain_digit_for_shift": ["label.recent"],
        "undo": ["label.undo", "box.undo_stroke"],
        "letter": ["label.type"],
        "shift_letter": ["label.type"],
        "mod_letter": None,
        "free": None,
        "sequence": None,
        "page": True,
        "shift_s_free": ["label.type"],
    }


@needs_node
def test_a_shortcut_that_is_not_available_does_nothing_and_is_not_listed():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, listHotkeys, listCommands }} = await import("{url}");
const seen = [];
let open = false;
registerHotkey({{ id: "go.data", after: "KeyG", codes: ["KeyD"], label: "g d", when: () => open, description: () => "Data", handler: () => seen.push("data") }});
registerHotkey({{ id: "project.import", label: "", when: () => open, description: () => "Import", handler: () => seen.push("import") }});
initHotkeys();
const press = (code) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}} }});
const before = {{ keys: listHotkeys().length, commands: listCommands().length }};
press("KeyG"); press("KeyD");
open = true;
press("KeyG"); press("KeyD");
console.log(JSON.stringify({{ before, seen, keys: listHotkeys().length, commands: listCommands().length }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    assert json.loads(done.stdout) == {
        "before": {"keys": 0, "commands": 0},
        "seen": ["data"],
        "keys": 1,
        "commands": 2,
    }


@needs_node
def test_an_alt_shortcut_fires_only_with_alt_keeps_it_when_remapped_and_clashes_only_with_alt_keys():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
const saved = new Map();
globalThis.window = {{ localStorage: {{ getItem: (key) => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value) }} }};
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const hot = await import("{url}");
const seen = [];
hot.registerHotkey({{ id: "activity.running", codes: ["KeyQ"], alt: true, label: "Alt + Q", description: () => "Running", handler: () => seen.push("running") }});
hot.registerHotkey({{ id: "other.alt", codes: ["KeyW"], alt: true, label: "Alt + W", description: () => "Other", handler: () => seen.push("other") }});
hot.registerHotkey({{ id: "plain.q", codes: ["KeyQ"], label: "Q", description: () => "Plain", handler: () => seen.push("plain") }});
hot.initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
press("KeyQ", {{ altKey: true }});
press("KeyQ");
const out = {{ seen: [...seen] }};
out.clash = hot.findConflict("activity.running", "KeyW");   // Alt + W is taken
out.noClash = hot.findConflict("activity.running", "KeyD");  // plain keys of Label never clash with an Alt key
out.setFree = hot.setKey("activity.running", "KeyJ");
seen.length = 0;
press("KeyJ", {{ altKey: true }}); press("KeyJ"); press("KeyQ", {{ altKey: true }});
out.afterRemap = [...seen];
out.labels = hot.listHotkeys().map((item) => item.label);
out.remappable = hot.listRemappable().filter((item) => item.id === "activity.running").map((item) => [item.keys, item.alt]);
console.log(JSON.stringify(out));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    out = json.loads(done.stdout)
    assert out["seen"] == ["running", "plain"]
    assert out["clash"]["id"] == "other.alt"
    assert out["noClash"] is None and out["setFree"] is None
    assert out["afterRemap"] == ["running"]
    assert out["labels"] == ["Alt + J", "Alt + W", "Q"]
    assert out["remappable"] == [["Alt + J", True]]


@needs_node
def test_a_key_of_a_part_of_a_page_is_matched_by_code_follows_settings_and_clashes_only_in_its_place():
    script = f"""
const saved = new Map();
globalThis.window = {{ localStorage: {{ getItem: (key) => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value) }} }};
globalThis.HTMLElement = class {{ closest() {{ return this; }} }};
globalThis.document = {{ addEventListener() {{}}, querySelector: () => null }};
const hot = await import("{STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()}");
hot.declareHotkeys([
  {{ id: "w.pick", scope: "one", codes: ["KeyV"], label: "V", description: () => "pick" }},
  {{ id: "w.fit", scope: "one", codes: ["Digit0", "Numpad0"], label: "0", description: () => "fit", title: () => "Map: fit" }},
  {{ id: "w.other", scope: "two", codes: ["KeyV"], label: "V", description: () => "other" }},
  {{ id: "app.help", codes: ["Slash"], shift: true, label: "?", description: () => "help" }},
]);
const press = (code, extra = {{}}) => ({{ code, key: "м", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, ...extra }});
const is = (id, code, extra) => hot.isHotkey(id, press(code, extra));
const out = {{
  plain: is("w.pick", "KeyV"), shift: is("w.pick", "KeyV", {{ shiftKey: true }}), ctrl: is("w.pick", "KeyV", {{ ctrlKey: true }}),
  field: is("w.pick", "KeyV", {{ target: new HTMLElement() }}), pad: is("w.fit", "Numpad0"), unknown: is("nope", "KeyV"),
  sameScope: hot.findConflict("w.fit", "KeyV")?.id ?? null, otherScope: hot.findConflict("w.other", "Digit0"),
  fromApp: hot.findConflict("app.help", "KeyV", false)?.id ?? null,
  title: hot.listRemappable().find((item) => item.id === "w.fit").title,
}};
out.set = hot.setKey("w.pick", "KeyQ");
out.remapped = [is("w.pick", "KeyQ"), is("w.pick", "KeyV"), hot.hotkeyLabel("w.pick"), hot.hotkeyLabel("nope")];
hot.setKey("w.fit", "Digit9");
out.padAfter = is("w.fit", "Numpad0");
console.log(JSON.stringify(out));
"""  # noqa: E501 (JavaScript lines)
    out = run_node(script)
    assert [out[name] for name in ("plain", "shift", "ctrl", "field", "pad", "unknown")] == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]
    # the fit key is not a key of Label (where 0 fits too): another page, no clash
    assert out["sameScope"] == "w.pick" and out["otherScope"] is None and out["fromApp"] == "w.pick"
    assert out["title"] == "Map: fit" and out["set"] is None
    assert out["remapped"] == [True, False, "Q", ""] and out["padAfter"] is False
