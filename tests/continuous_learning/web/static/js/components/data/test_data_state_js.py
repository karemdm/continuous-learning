import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.web.pages import STATIC_DIR

FILTER_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "image-filter.js").as_uri())


@needs_node
def test_the_tab_of_data_is_remembered_per_project():
    keys = node_json(("components", "data", "data-state.js"), "tabKey", '[tabKey("p0001"), tabKey("p0002")]')
    assert keys == ["data_tab_p0001", "data_tab_p0002"]


@needs_node
def test_a_project_opens_on_its_own_remembered_tab_and_another_project_starts_on_images():
    shown = dom_run(
        ("components", "data", "data-state.js"),
        """
        globalThis.location = { hash: "#/p/p0001/data" };
        globalThis.history = { replaceState() {} };
        localStorage.setItem("cl." + mod.tabKey("p0001"), "tasks");
        const open = (id) => mod.createState({ root: document.createElement("div"),
          project: { id, name: id, type: "classification", classes: [] },
            signal: new AbortController().signal });
        return [open("p0001").tab, open("p0002").tab];
        """,
    )
    assert shown == ["tasks", "images"]


@needs_node
def test_a_link_with_notes_or_issues_presses_the_chip_once_and_the_grid_asks_for_them():
    shown = dom_run(
        ("components", "data", "data-state.js"),
        """
        globalThis.location = { hash: "#/p/p0001/data?notes=1&issues=1" };
        globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
        const s = mod.createState({ root: document.createElement("div"),
          project: { id: "p0001", name: "P", type: "detection", classes: [] },
            signal: new AbortController().signal });
        s.tags = { names: ["night"], mode: "any" };
        return { marks: s.marks, hash: location.hash, query: mod.gridScope(s, { task: null, job: null }) };
        """,
    )
    assert shown["marks"]["notes"] is True and shown["marks"]["issues"] is True
    assert "notes=1" not in shown["hash"] and "issues=1" not in shown["hash"]
    assert shown["query"] == {
        "type": "detection",
        "tag": ["night"],
        "geometry_issues": "true",
        "open_notes": "true",
    }


@needs_node
def test_the_row_open_notes_of_overview_presses_the_notes_chip():
    shown = dom_run(
        ("components", "data", "data-state.js"),
        "const filters = await import("
        + FILTER_URL
        + """);
        globalThis.location = { hash: "#/p/p0001/data" };
        globalThis.history = { replaceState() {} };
        filters.requestFilter("p0001", { kind: "all", classIds: [], marks: { notes: true } });
        const s = mod.createState({ root: document.createElement("div"),
          project: { id: "p0001", name: "P", type: "classification", classes: [] },
            signal: new AbortController().signal });
        return s.marks;
        """,
    )
    assert shown["notes"] is True and shown["flagged"] is False


@needs_node
def test_the_address_names_the_tab_of_data_and_wins_over_the_remembered_one():
    tabs = node_json(
        ("components", "data", "data-state.js"),
        "tabFromRoute",
        '[tabFromRoute("#/p/p0001/data?tab=curation", "tasks"), tabFromRoute("#/p/p0001/data", "tasks"),'
        ' tabFromRoute("#/p/p0001/data?tab=nope", ""), tabFromRoute("#/p/p0001/data", ""),'
        ' tabFromRoute("#/p/p0001/data?tab=map", "curation")]',
    )
    assert tabs == ["curation", "tasks", "images", "images", "map"]


@needs_node
def test_the_open_tab_is_written_in_the_address_and_images_leaves_it_out():
    hashes = node_json(
        ("components", "data", "data-state.js"),
        "routeWithTab",
        '[routeWithTab("#/p/p0001/data?segment=review", "curation"),'
        ' routeWithTab("#/p/p0001/data?tab=tasks", "images")]',
    )
    assert (
        hashes[0].startswith("#/p/p0001/data?")
        and "tab=curation" in hashes[0]
        and "segment=review" in hashes[0]
    )
    assert hashes[1] == "#/p/p0001/data"


@needs_node
def test_the_task_and_job_shown_are_written_in_the_address_and_read_back():
    shown = node_json(
        ("components", "data", "data-state.js"),
        "routeWithScope, scopeFromRoute, tabFromRoute",
        '[routeWithScope("#/p/p0001/data?class=c001", { task: 2, job: 3 }),'
        ' routeWithScope("#/p/p0001/data?task=2&job=3", { task: null, job: null }),'
        ' scopeFromRoute("#/p/p0001/data?task=2&job=3"), scopeFromRoute("#/p/p0001/data?job=3"),'
        ' scopeFromRoute("#/p/p0001/data?task=x"), scopeFromRoute("#/p/p0001/data?task=4"),'
        ' tabFromRoute("#/p/p0001/data?task=4", "tasks", true),'
        ' tabFromRoute("#/p/p0001/data?task=4&tab=tasks", "", true)]',
    )
    assert "class=c001" in shown[0] and "task=2" in shown[0] and "job=3" in shown[0]
    assert shown[1] == "#/p/p0001/data"
    nothing = {"task": None, "job": None}
    assert shown[2:6] == [{"task": 2, "job": 3}, nothing, nothing, {"task": 4, "job": None}]
    assert shown[6:] == ["images", "tasks"]


def test_data_shows_tasks_then_images_then_curation_then_map():
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert (
        page.index('id="data-tab-tasks"')
        < page.index('id="data-tab-images"')
        < page.index('id="data-tab-curation"')
        < page.index('id="data-tab-map"')
    )
    assert (
        'id="data-tab-images" aria-controls="data-library" aria-selected="true"' in page
    )  # Images opens first


@needs_node
def test_a_filter_asked_by_a_link_opens_the_images_tab_over_the_remembered_one():
    shown = dom_run(
        ("components", "data", "data-state.js"),
        "const filters = await import("
        + FILTER_URL
        + """);
        globalThis.location = { hash: "#/p/p0001/data" };
        globalThis.history = { replaceState() {} };
        localStorage.setItem("cl." + mod.tabKey("p0001"), "curation");
        const open = () => mod.createState({ root: document.createElement("div"),
          project: { id: "p0001", name: "P", type: "detection", classes: [] },
            signal: new AbortController().signal });
        filters.requestFilter("p0001", { kind: "all", classIds: [], marks: { checked: false } });
        const asked = open();
        return [asked.tab, asked.marks.checked, open().tab];
        """,
    )
    assert shown == ["images", False, "curation"]


@needs_node
def test_the_order_of_the_grid_is_read_from_and_kept_in_the_address():
    shown = node_json(
        ("components", "data", "data-state.js"),
        "orderFromRoute, orderQuery, routeWithOrder",
        """[
          orderFromRoute("#/p/p0001/data"),
          orderFromRoute("#/p/p0001/data?sort=name&dir=desc"),
          orderFromRoute("#/p/p0001/data?sort=class"),
          routeWithOrder("#/p/p0001/data?sort=name", { key: "added", descending: false }),
          routeWithOrder("#/p/p0001/data", { key: "pixels", descending: true }),
          orderQuery({ key: "added", descending: false }),
          orderQuery({ key: "added", descending: true }),
        ]""",
    )
    assert shown == [
        {"key": "added", "descending": False},
        {"key": "name", "descending": True},
        {"key": "added", "descending": False},
        "#/p/p0001/data",
        "#/p/p0001/data?sort=pixels&dir=desc",
        {},
        {"order_by": "added", "descending": "true"},
    ]


@needs_node
def test_the_file_name_search_is_read_from_and_kept_in_the_address():
    shown = node_json(
        ("components", "data", "data-state.js"),
        "routeWithSearch, searchFromRoute",
        """[
          searchFromRoute("#/p/p0001/data"),
          searchFromRoute("#/p/p0001/data?q=%20red%20&sort=name"),
          searchFromRoute("#/p/p0001/data?q=" + "x".repeat(300)).length,
          routeWithSearch("#/p/p0001/data?sort=name", " red "),
          routeWithSearch("#/p/p0001/data?q=red", ""),
        ]""",
    )
    assert shown == ["", "red", 200, "#/p/p0001/data?sort=name&q=red", "#/p/p0001/data"]
