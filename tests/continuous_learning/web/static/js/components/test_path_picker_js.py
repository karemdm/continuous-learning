# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "path-picker.js")

# A server with three folders: /home/me (home), /data with a subfolder, a JSON file and a photo, and /data/sub.
SERVER = """
const requests = [];
const tree = {
  "/home/me": [],
  "/data": [
    { name: "sub", path: "/data/sub", kind: "folder", modified: "2026-01-02T10:00:00+00:00" },
    { name: "a.json", path: "/data/a.json", kind: "file", modified: "2026-01-01T10:00:00+00:00" },
    { name: "cat.jpg", path: "/data/cat.jpg", kind: "file", modified: "2026-01-03T10:00:00+00:00" },
  ],
  "/data/sub": [],
};
const answer = (body, status = 200) => ({ ok: status < 400, status, json: async () => body, headers: new Headers() });
globalThis.fetch = async (url) => {
  requests.push(String(url));
  if (String(url).startsWith("/api/browse/places")) {
    return answer({ places: [{ key: "home", name: "me", path: "/home/me" }, { key: "volume", name: "USB", path: "/media/me/USB" }] });
  }
  const query = new URL(String(url), "http://x").searchParams;
  const path = query.get("path") || "/home/me";
  if (!(path in tree)) {
    return answer({ code: "folder_not_found", params: {} }, 422);
  }
  const files = query.get("files");
  const entries = tree[path].filter((e) => e.kind === "folder" || files === "all" || (files && e.name.endsWith(files === "images" ? ".jpg" : `.${files}`)));
  const parent = path === "/data/sub" ? "/data" : "/";
  return answer({ path, parent, home: "/home/me", drives: [], truncated: false, empty: entries.length === 0, entries });
};
const settle = async () => { for (let k = 0; k < 8; k++) await tick(); };
const input = document.createElement("input");
const typed = [];
input.addEventListener("input", () => typed.push(input.value));
const key = (target, name) => target.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key: name }));
const make = (options = {}) => {
  const picker = mod.createPathPicker({ input, id: "p", ...options });
  document.body.append(picker.row);
  return picker;
};
const dialog = () => document.querySelector("#p-dialog");
const rows = () => [...document.querySelectorAll(".path-row")];
const row = (name) => rows().find((r) => r.textContent.includes(name));
const selected = () => document.querySelector(".path-row[aria-selected=true]")?.textContent;
const crumbs = () => [...document.querySelectorAll(".path-crumb")].map((b) => b.textContent);
const open = async () => { document.querySelector("#p-browse").click(); await settle(); };
"""


@needs_node
def test_browse_opens_a_window_at_the_typed_folder_and_use_this_folder_fills_the_field():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make();
        input.value = "/data";
        await open();
        const opened = { open: dialog().open, title: document.querySelector("#p-title").textContent, crumbs: crumbs(), rows: rows().map((r) => r.textContent), places: [...document.querySelectorAll(".path-place")].map((b) => b.textContent) };
        row("sub").dispatchEvent(new Event("dblclick"));
        await settle();
        const inside = crumbs();
        document.querySelector("#p-choose").click();
        return { opened, inside, typed, closed: dialog() === null, focused: document.activeElement === input, recent: localStorage.getItem("cl.picker_recent:import") };
        """,
    )
    assert shown["opened"]["open"] is True and shown["opened"]["title"] == "ui.browse.title_folder"
    assert shown["opened"]["crumbs"] == ["/", "data"]
    assert shown["opened"]["rows"][0].startswith("sub") and len(shown["opened"]["rows"]) == 1
    assert shown["opened"]["places"] == ["ui.browse.place.home", "USB"]
    assert shown["inside"] == ["/", "data", "sub"]
    assert shown["typed"] == ["/data/sub"] and shown["closed"] and shown["focused"]
    assert shown["recent"] == '["/data/sub"]'


@needs_node
def test_a_folder_field_with_images_shows_them_dimmed_and_never_chooses_them():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make({ types: ["images"] });
        input.value = "/data";
        await open();
        row("cat.jpg").dispatchEvent(new Event("dblclick"));
        await settle();
        const types = [...document.querySelectorAll("#p-type option")].map((o) => o.value);
        return { asked: requests.filter((r) => !r.includes("places")), dimmed: row("cat.jpg").getAttribute("aria-disabled"), open: dialog().open, types };
        """,
    )
    assert shown["asked"] == ["/api/browse?path=%2Fdata&drives=false&files=images"]
    assert shown["dimmed"] == "true" and shown["open"] is True
    assert shown["types"] == ["images", "all"]


@needs_node
def test_a_plain_folder_field_lists_only_folders_until_all_files_is_picked():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make();
        input.value = "/data";
        await open();
        const select = document.querySelector("#p-type");
        const types = [...select.options].map((o) => o.value);
        const before = rows().length;
        select.value = "all";
        select.dispatchEvent(new Event("change"));
        await settle();
        return { asked: requests.filter((r) => !r.includes("places")), types, hidden: select.hidden, before, after: rows().length };
        """,
    )
    assert shown["types"] == ["folders", "all"] and shown["hidden"] is False
    assert shown["asked"] == [
        "/api/browse?path=%2Fdata&drives=false",
        "/api/browse?path=%2Fdata&drives=false&files=all",
    ]
    assert shown["before"] == 1 and shown["after"] == 3


@needs_node
def test_a_file_field_starts_at_the_folder_of_the_typed_file_and_open_chooses_the_file_selected():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const picker = make();
        picker.setMode("json");
        input.value = "/data/a.json";
        await open();
        const first = [document.querySelector("#p-choose").disabled, selected()];
        const types = [...document.querySelectorAll("#p-type option")].map((o) => o.value);
        key(document.querySelector(".path-rows"), "ArrowUp");
        const onFolder = document.querySelector("#p-choose").disabled;
        key(document.querySelector(".path-rows"), "ArrowDown");
        document.querySelector("#p-choose").click();
        return { asked: requests.filter((r) => !r.includes("places")), first, types, onFolder, value: input.value, closed: dialog() === null, recent: localStorage.getItem("cl.picker_recent:json") };
        """,
    )
    assert shown["asked"] == ["/api/browse?path=%2Fdata&drives=false&files=json"]
    assert shown["first"][0] is False and shown["first"][1].startswith("a.json")
    assert shown["types"] == ["json", "all"] and shown["onFolder"] is True
    assert shown["value"] == "/data/a.json" and shown["closed"] and shown["recent"] == '["/data"]'


@needs_node
def test_a_field_of_a_folder_or_a_file_uses_the_folder_shown_or_opens_the_file_selected():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const picker = make();
        picker.setMode("either");
        input.value = "/data/sub";
        await open();
        const choose = document.querySelector("#p-choose");
        const first = [document.querySelector("#p-title").textContent, choose.textContent, choose.disabled, selected()];
        const types = [...document.querySelectorAll("#p-type option")].map((o) => o.value);
        const type = document.querySelector("#p-type");
        type.value = "all";
        type.dispatchEvent(new Event("change"));
        await settle();
        row("a.json").click();
        const onFile = [choose.textContent, choose.disabled];
        choose.click();
        const file = [input.value, localStorage.getItem("cl.picker_recent:either")];
        await open();
        row("sub").click();
        document.querySelector("#p-choose").click();
        return { first, types, onFile, file, folder: input.value };
        """,
    )
    assert shown["first"] == ["ui.browse.title_either", "ui.browse.use_folder", False, shown["first"][3]]
    assert shown["first"][3].startswith("sub") and shown["types"] == ["xml", "all"]
    assert shown["onFile"] == ["ui.browse.open", False]
    assert shown["file"] == ["/data/a.json", '["/data"]']
    # a folder selected in the list: the folder shown is used, as in a folder field
    assert shown["folder"] == "/data"


@needs_node
def test_the_keys_move_open_go_up_jump_and_escape_closes():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make({ types: ["images"] });
        input.value = "/data";
        await open();
        const list = document.querySelector(".path-rows");
        key(list, "End");
        const end = list.getAttribute("aria-activedescendant");
        key(list, "s");
        const jumped = selected();
        key(list, "Enter");
        await settle();
        const inside = crumbs();
        key(list, "Backspace");
        await settle();
        const back = [crumbs(), selected()];
        let reached = false;
        document.addEventListener("keydown", () => (reached = true));
        key(list, "Escape");
        return { end, jumped, inside, back, reached, closed: dialog() === null, value: input.value };
        """,
    )
    assert shown["end"] == "p-row-1" and shown["jumped"].startswith("sub")
    assert shown["inside"] == ["/", "data", "sub"]
    assert shown["back"][0] == ["/", "data"] and shown["back"][1].startswith("sub")
    assert shown["reached"] is False and shown["closed"] is True and shown["value"] == "/data"


@needs_node
def test_a_refused_folder_shows_home_with_the_reason_and_a_pasted_file_path_selects_the_file():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const picker = make();
        picker.setMode("json");
        input.value = "/gone/x.json";
        await open();
        const fallback = [crumbs(), document.querySelector("#p-note").textContent];
        const paste = Object.assign(new Event("paste", { bubbles: true, cancelable: true }), { clipboardData: { getData: () => '"/data/a.json"' } });
        document.querySelector(".path-rows").dispatchEvent(paste);
        await settle();
        return { fallback, crumbs: crumbs(), selected: selected(), note: document.querySelector("#p-note").textContent };
        """,
    )
    assert shown["fallback"][0] == ["/", "home", "me"] and "folder_not_found" in shown["fallback"][1]
    assert shown["crumbs"] == ["/", "data"] and shown["selected"].startswith("a.json")
    assert shown["note"] == ""


@needs_node
def test_a_new_address_closes_the_window_and_a_mistyped_path_stays_in_the_field_with_its_reason():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make();
        await open();
        document.querySelector("#p-edit").click();
        const field = document.querySelector("#p-typed");
        field.value = "/gone";
        key(field, "Enter");
        await settle();
        const refused = [field.hidden, field.value, field.getAttribute("aria-invalid"), document.querySelector("#p-note").textContent];
        field.value = "/data";
        key(field, "Enter");
        await settle();
        const fixed = [field.hidden, field.getAttribute("aria-invalid"), crumbs()];
        window.dispatchEvent(new Event("hashchange"));
        return { refused, fixed, open: dialog() !== null };
        """,
    )
    assert shown["refused"][:3] == [False, "/gone", "true"] and "folder_not_found" in shown["refused"][3]
    assert shown["fixed"] == [True, None, ["/", "data"]] and shown["open"] is False


@needs_node
def test_with_an_empty_field_the_picker_starts_at_the_recent_folder_of_its_kind():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        localStorage.setItem("cl.picker_recent:export", JSON.stringify(["/data/sub"]));
        localStorage.setItem("cl.picker_recent:import", JSON.stringify(["/data"]));
        make({ create: true, needsEmpty: true });
        await open();
        const recent = [...document.querySelectorAll(".path-place")].map((b) => [b.textContent, b.getAttribute("aria-current")]);
        return { crumbs: crumbs(), recent, note: document.querySelector("#p-note").textContent, make: document.querySelector("#p-new").hidden };
        """,
    )
    assert shown["crumbs"] == ["/", "data", "sub"]
    assert shown["recent"][-1] == ["sub", "location"]
    assert shown["note"] == "ui.browse.empty" and shown["make"] is False


@needs_node
def test_the_export_example_is_one_path_of_the_system_of_the_browser():
    shown = dom_run(
        MODULE,
        """
        const agents = [{ userAgentData: { platform: "macOS" } }, { platform: "Win32" }, { userAgent: "X11; Linux x86_64" }, {}];
        return { systems: agents.map((agent) => mod.browserSystem(agent)), examples: agents.map((agent) => mod.exportFolderExample(agent)) };
        """,
    )
    assert shown["systems"] == ["mac", "windows", "linux", "linux"]
    assert shown["examples"] == [
        f"ui.export.folder.placeholder.{name}" for name in ("mac", "windows", "linux", "linux")
    ]


@needs_node
def test_a_filter_that_keeps_nothing_says_so_and_clearing_it_removes_the_note():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        make();
        input.value = "/data";
        await open();
        const filter = document.querySelector("#p-filter");
        const note = () => document.querySelector("#p-note").textContent;
        filter.value = "zzz";
        filter.dispatchEvent(new Event("input"));
        const none = [rows().length, note()];
        filter.value = "";
        filter.dispatchEvent(new Event("input"));
        return { none, after: [rows().length, note()] };
        """,
    )
    assert shown["none"] == [0, "ui.browse.no_match"]
    assert shown["after"][1] == ""
