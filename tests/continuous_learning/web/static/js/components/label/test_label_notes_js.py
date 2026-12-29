# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

MODULE = ("components", "label", "label-notes.js")

# a Label screen of a job with one open note on its image; the selected shape is s1
SCREEN = """
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  const path = decodeURIComponent(String(url)).replace("/api/projects/p1/types/detection", "");
  requests.push([init.method ?? "GET", path, init.body ? JSON.parse(init.body) : null]);
  const notes = path.includes("image=") ? [{ id: 7, text: "box too wide", author: "me", created: "2026-12-01T10:00:00Z", resolved: null, shape: null }] : [];
  return { ok: true, status: 200, json: async () => ({ notes }), headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); };
const tabs = [];
const focused = [];  // the image takes the keys back
const s = { project: { id: "p1", type: "detection" }, scope: { task: 3, job: 2 }, canvas: { element: { focus: () => focused.push(true) } }, tabs: { show: (tab) => tabs.push(tab), refresh() {} },
  queue: { current: () => ({ id: "i1" }), indexOfId: () => -1, select() {} } };
const head = document.createElement("div");
const badge = document.createElement("span");
head.append(badge);
s.notes = mod.labelNotes(s, badge, { selected: () => "s1", describeShape: () => "box 1" });
document.body.append(head, s.notes.element);
"""


@needs_node
def test_label_notes_list_write_and_resolve_the_notes_of_the_image_and_of_the_job():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.notes.show({ id: "i1" });
        await settle();
        const read = requests.splice(0);
        const input = s.notes.element.querySelector(".notes-input");
        input.value = "check the label";
        input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" }));
        await settle();
        const written = requests.splice(0)[0];
        s.notes.element.querySelector(".note-resolve").click();
        await settle();
        return { read, written, resolved: requests[0], listed: s.notes.element.querySelector(".note-text").textContent,
          count: s.notes.count(), max: input.getAttribute("maxlength"), next: head.children[1] === s.notes.button };
        """,
    )
    assert shown["read"] == [
        ["GET", "/notes?image=i1", None],
        ["GET", "/notes?task=3&job=2&state=open", None],
    ]
    assert shown["written"] == ["POST", "/notes", {"image": "i1", "text": "check the label", "shape": "s1"}]
    assert shown["resolved"] == ["POST", "/notes/7/resolve", {"resolved": True}]
    assert shown["listed"] == "box too wide" and shown["count"] == 1
    assert shown["max"] == "500" and shown["next"] is True  # the Note button sits after the flag badge


@needs_node
def test_the_next_image_of_the_same_job_reads_only_its_own_notes_and_the_tab_reads_the_job_again():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.notes.show({ id: "i1" });
        await settle();
        requests.splice(0);
        s.notes.show({ id: "i2" });
        await settle();
        const next = requests.splice(0);
        s.notes.open();
        await settle();
        return { next, opened: requests };
        """,
    )
    assert shown["next"] == [["GET", "/notes?image=i2", None]]
    assert shown["opened"] == [
        ["GET", "/notes?image=i2", None],
        ["GET", "/notes?task=3&job=2&state=open", None],
    ]


@needs_node
def test_shift_t_and_the_note_button_open_the_notes_tab():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const key = mod.noteKey(s);
        const matches = [key.match({ code: "KeyT", key: "T", shiftKey: true }), key.match({ code: "KeyT", key: "t", shiftKey: false })];
        key.handler();
        s.notes.button.click();
        const tab = mod.notesTab(s);
        return { matches, tabs, focused: document.activeElement === s.notes.element.querySelector(".notes-input"), tab: [tab.id, tab.label, tab.panel === s.notes.element] };
        """,
    )
    assert shown == {
        "matches": [True, False],
        "tabs": ["notes", "notes"],
        "focused": True,
        "tab": ["notes", "ui.notes.tab", True],
    }


def test_both_label_screens_have_the_note_button_the_tab_and_shift_t():
    # the wiring of the whole Label screens and the style sheet: no runtime equivalent in Node
    for module, badge in (
        (("label", "label-init.js"), 's.notes = labelNotes(s, q(s, "#label-flag-badge"));'),
        (("boxes", "box-build.js"), 's.notes = labelNotes(s, s.q("#label-flag-badge"), {'),
    ):
        built = read_static("js", "components", *module)
        assert badge in built and "notes: s.notes });" in built and "notesTab(s)," in built
    wire = read_static("js", "components", "label", "label-wire.js")
    assert wire.index("noteKey(s),") < wire.index("match: isLetter")  # Shift + T before the class search
    assert "noteKey(s)," in read_static("js", "components", "boxes", "box-shortcuts.js")
    assert ".label-note-button {" in read_static("css", "flags.css")


def test_the_new_note_field_takes_the_whole_width_of_the_panel():
    # beside the Add button it was about 100 px wide and cut its own placeholder
    assert ".note-form .input { flex: 1 1 100%;" in read_static("css", "flags.css")


@needs_node
def test_enter_and_escape_in_the_note_box_give_the_keys_back_to_the_image():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        s.notes.show({ id: "i1" });
        await settle();
        const input = s.notes.element.querySelector(".notes-input");
        const key = (name) => input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: name }));
        input.value = "check the label";
        key("Enter");
        await settle();
        const written = focused.length;
        key("Escape");
        return [written, focused.length];
        """,
    )
    assert shown == [1, 2]


@needs_node
def test_a_screen_without_shapes_names_the_note_of_the_image_only():
    shown = dom_run(
        MODULE,
        SCREEN
        + """
        const plain = mod.labelNotes(s, badge);
        plain.show({ id: "i1" });
        s.notes.show({ id: "i1" });
        await settle();
        const words = (notes) => [notes.element.querySelector(".field-label").textContent, notes.element.querySelector(".note-meta").textContent];
        return [plain.button.title, plain.keyText(), s.notes.button.title, s.notes.keyText(), ...words(plain), ...words(s.notes)];
        """,
    )
    assert shown == [
        "ui.notes.button_title_image",
        "ui.notes.key_image",
        "ui.notes.button_title",
        "ui.notes.key",
        "ui.notes.label_new",
        "ui.notes.meta",  # who and when only: a note there is always about the image
        "ui.notes.label_shape",
        "ui.notes.on_image · ui.notes.meta",
    ]
