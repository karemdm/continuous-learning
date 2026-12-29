# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "picker", "picker-list.js")

LIST = """
const opened = [];
let ups = 0;
const s = { id: "p", mode: "folder", filter: document.createElement("input"), changed: () => {}, open: (index) => opened.push(index), goUp: () => (ups += 1) };
s.data = { entries: [
  { name: "photo 10.jpg", path: "/d/photo 10.jpg", kind: "file", modified: "2026-01-05T00:00:00+00:00" },
  { name: "Beta", path: "/d/Beta", kind: "folder", modified: "2026-01-01T00:00:00+00:00" },
  { name: "photo 9.jpg", path: "/d/photo 9.jpg", kind: "file", modified: "2026-01-03T00:00:00+00:00" },
  { name: "alpha", path: "/d/alpha", kind: "folder", modified: "2026-01-04T00:00:00+00:00" },
  { name: "notes", path: "/d/notes", kind: "file", modified: null },
] };
const table = mod.createList(s);
document.body.append(table);
const names = () => s.view.map((entry) => entry.name);
const key = (name, extra = {}) => s.rows.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name }, extra));
"""


@needs_node
def test_folders_come_first_and_each_column_sorts_both_ways():
    shown = dom_run(
        MODULE,
        LIST
        + """
        mod.showRows(s);
        const byName = names();
        s.head.querySelector("[data-key=modified]").click();
        const byTime = names();
        s.head.querySelector("[data-key=modified]").click();
        const byTimeDown = [names(), s.head.querySelector("[data-key=modified]").className];
        mod.sortBy(s, "type");
        return { byName, byTime, byTimeDown, byType: names() };
        """,
    )
    assert shown["byName"] == ["alpha", "Beta", "notes", "photo 9.jpg", "photo 10.jpg"]
    assert shown["byTime"] == ["Beta", "alpha", "notes", "photo 9.jpg", "photo 10.jpg"]
    assert shown["byTimeDown"][0] == ["alpha", "Beta", "photo 10.jpg", "photo 9.jpg", "notes"]
    assert "is-sorted" in shown["byTimeDown"][1] and "is-down" in shown["byTimeDown"][1]
    assert shown["byType"] == [
        "alpha",
        "Beta",
        "photo 9.jpg",
        "photo 10.jpg",
        "notes",
    ]  # "JPG" before the key of File


@needs_node
def test_the_type_is_folder_the_extension_or_file_and_the_filter_keeps_matching_names():
    shown = dom_run(
        MODULE,
        LIST
        + """
        const types = s.data.entries.map((entry) => mod.typeText(entry));
        s.filter.value = "PHOTO";
        mod.showRows(s);
        return { types, kept: names(), lines: s.rows.children.length, dimmed: s.rows.children[0].getAttribute("aria-disabled") };
        """,
    )
    assert shown["types"] == ["JPG", "ui.browse.folder", "JPG", "ui.browse.folder", "ui.browse.file"]
    assert (
        shown["kept"] == ["photo 9.jpg", "photo 10.jpg"] and shown["lines"] == 2 and shown["dimmed"] == "true"
    )


@needs_node
def test_arrows_home_end_and_pages_move_enter_opens_backspace_goes_up_and_letters_jump():
    shown = dom_run(
        MODULE,
        LIST
        + """
        mod.showRows(s, "/d/Beta");
        const start = s.active;
        key("ArrowDown");
        const down = s.active;
        key("End");
        const end = [s.active, s.rows.getAttribute("aria-activedescendant")];
        key("PageUp");
        const page = s.active;
        key("Enter");
        key("Backspace");
        key("ArrowUp", { altKey: true });
        key("p");
        const p = s.active;
        key("h");
        const ph = s.active;
        key("z");
        const kept = s.active;
        return { start, down, end, page, opened, ups, p, ph, kept };
        """,
    )
    assert shown["start"] == 1 and shown["down"] == 2 and shown["end"] == [4, "p-row-4"]
    assert shown["page"] == 0 and shown["opened"] == [0] and shown["ups"] == 2
    assert shown["p"] == 3 and shown["ph"] == 3 and shown["kept"] == 3


@needs_node
def test_a_click_selects_a_double_click_opens_and_a_tap_opens_at_once():
    shown = dom_run(
        MODULE,
        LIST
        + """
        mod.showRows(s);
        s.rows.children[1].click();
        const clicked = [s.active, s.rows.children[1].getAttribute("aria-selected"), opened.length];
        s.rows.children[1].dispatchEvent(new Event("dblclick"));
        s.rows.children[0].dispatchEvent(Object.assign(new Event("click"), { pointerType: "touch" }));
        return { clicked, opened, usable: [mod.usable(s, s.view[0]), mod.usable(s, s.view[3]), mod.usable({ mode: "csv" }, s.view[3])] };
        """,
    )
    assert shown["clicked"] == [1, "true", 0] and shown["opened"] == [1, 0]
    assert shown["usable"] == [True, False, True]
