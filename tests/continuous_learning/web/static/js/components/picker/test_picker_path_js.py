# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "picker", "picker-path.js")

BAR = """
const went = [];
const s = { id: "p", data: { path: "/data/sub" }, rows: document.createElement("ul"), go: async (path, typed) => (went.push([path, typed]), true) };
const bar = mod.createPathBar(s);
document.body.append(bar);
mod.showPath(s);
const key = (name) => s.typed.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name }));
"""


@needs_node
def test_a_path_is_cut_into_its_folders_on_every_system():
    shown = dom_run(
        MODULE,
        """
        return ["C:\\\\Users\\\\me", "D:\\\\", "\\\\\\\\host\\\\share\\\\photos", "/home/me", "/", ""].map((path) => mod.pathParts(path));
        """,
    )
    assert shown == [
        [
            {"name": "C:\\", "path": "C:\\"},
            {"name": "Users", "path": "C:\\Users"},
            {"name": "me", "path": "C:\\Users\\me"},
        ],
        [{"name": "D:\\", "path": "D:\\"}],
        [
            {"name": "\\\\host\\share\\", "path": "\\\\host\\share\\"},
            {"name": "photos", "path": "\\\\host\\share\\photos"},
        ],
        [{"name": "/", "path": "/"}, {"name": "home", "path": "/home"}, {"name": "me", "path": "/home/me"}],
        [{"name": "/", "path": "/"}],
        [],
    ]


@needs_node
def test_a_folder_of_the_bar_opens_and_the_last_one_is_the_folder_shown():
    shown = dom_run(
        MODULE,
        BAR
        + """
        const buttons = [...bar.querySelectorAll(".path-crumb")];
        buttons[1].click();
        return { names: buttons.map((b) => [b.textContent, b.getAttribute("aria-current")]), went };
        """,
    )
    assert shown["names"] == [["/", None], ["data", None], ["sub", "location"]]
    assert shown["went"] == [["/data", None]]


@needs_node
def test_a_click_on_the_free_part_types_a_path_enter_opens_it_and_escape_only_leaves_the_field():
    shown = dom_run(
        MODULE,
        BAR
        + """
        bar.click();
        const typing = [s.typed.hidden, s.crumbs.hidden, s.typed.value, document.activeElement === s.typed];
        s.typed.value = "  /data  ";
        key("Enter");
        await tick();
        const opened = [s.typed.hidden, document.activeElement === s.rows];
        mod.startTyping(s);
        let reached = false;
        document.body.addEventListener("keydown", () => (reached = true));
        key("Escape");
        return { typing, opened, went, reached, back: s.typed.hidden };
        """,
    )
    assert shown["typing"] == [False, True, "/data/sub", True]
    assert shown["opened"] == [True, True] and shown["went"] == [["/data", True]]
    assert shown["reached"] is False and shown["back"] is True


@needs_node
def test_a_path_pasted_over_the_whole_field_opens_at_once():
    shown = dom_run(
        MODULE,
        BAR
        + """
        mod.startTyping(s);
        s.typed.selectionStart = 0;
        s.typed.selectionEnd = s.typed.value.length;
        const paste = Object.assign(new Event("paste", { cancelable: true }), { clipboardData: { getData: () => "C:\\\\Photos" } });
        s.typed.dispatchEvent(paste);
        await tick();
        return { went, hidden: s.typed.hidden };
        """,
    )
    assert shown == {"went": [["C:\\Photos", True]], "hidden": True}
