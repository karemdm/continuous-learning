# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

# a trash with `COUNT` projects (their size is known, the page does not show it); `BUSY` says whether the queue is busy
SETUP = """
const asked = [];
const projects = [
  { id: "p 1", name: "Parts", deleted_at: "2026-01-01T00:00:00Z", bytes: 2048 },
  { id: "p2", name: "Gears", deleted_at: "2026-01-02T00:00:00Z", bytes: 1024 },
].slice(0, COUNT);
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push([init.method ?? "GET", path]);
  const body = path === "/api/trash"
    ? { projects, busy: BUSY ? "learning" : null }
    : { name: "Parts" };
  return { ok: true, status: 200, headers: new Headers(), json: async () => body };
};
const region = document.createElement("div");
region.id = "toasts";
const page = document.createElement("div");
page.className = "view-page";
const badge = document.createElement("span");
badge.setAttribute("data-trash-count", "");
badge.hidden = true;
const body = document.createElement("div");
body.setAttribute("data-trash-body", "");
page.append(badge, body);
document.body.append(region, page);
await mod.showTrash(page);
const button = (name) => body.querySelector(`[data-trash="${name}"]`);
const confirm = async (name) => {
  asked.length = 0;
  button(name).click();
  document.querySelector("dialog .dialog-foot .btn-danger").click();
  await tick();
  return asked.filter(([method]) => method !== "GET");
};
"""


@needs_node
def test_the_page_lists_restores_deletes_and_empties_through_the_api():
    shown = dom_run(
        ("components", "trash-page.js"),
        "const BUSY = false;\nconst COUNT = 2;\n"
        + SETUP
        + """
        const listed = [asked.slice(), [...body.querySelectorAll(".storage-row span")].map((span) => span.textContent)];
        asked.length = 0;
        button("restore").click();
        await tick();
        const restored = asked.filter(([method]) => method !== "GET");
        const tab = [badge.textContent, badge.hidden];
        return { listed, tab, restored, deleted: await confirm("delete"), emptied: await confirm("empty") };
        """,
    )
    read, texts = shown["listed"]
    assert read == [["GET", "/api/trash"]]  # the list says itself whether a job keeps it
    assert not any("2048" in text or "KB" in text or "kB" in text for text in texts)  # no size on this page
    assert shown["tab"] == ["2", False]  # the Trash tab says how many projects it holds
    assert shown["restored"] == [["POST", "/api/trash/p%201/restore"]]
    assert shown["deleted"] == [["DELETE", "/api/trash/p%201"]]
    assert shown["emptied"] == [["POST", "/api/storage/trash/clear"]]


@needs_node
def test_a_trash_with_one_project_has_no_empty_button_that_repeats_delete_for_good():
    shown = dom_run(
        ("components", "trash-page.js"),
        "const BUSY = false;\nconst COUNT = 1;\n"
        + SETUP
        + "return ['restore', 'delete', 'empty'].map((name) => button(name) !== null);",
    )
    assert shown == [True, True, False]


@needs_node
def test_an_empty_trash_draws_no_empty_button():
    shown = dom_run(
        ("components", "trash-page.js"),
        "const BUSY = false;\nconst COUNT = 0;\n" + SETUP + "return button('empty') !== null;",
    )
    assert shown is False


@needs_node
def test_delete_for_good_waits_for_the_queue_and_restore_does_not():
    shown = dom_run(
        ("components", "trash-page.js"),
        "const BUSY = true;\nconst COUNT = 2;\n"
        + SETUP
        + "return ['restore', 'delete', 'empty'].map((name) => button(name).disabled);",
    )
    assert shown == [False, True, True]


@needs_node
def test_the_note_about_a_running_process_shows_only_while_the_trash_has_projects():
    notes = [
        dom_run(
            ("components", "trash-page.js"),
            f"const BUSY = true;\nconst COUNT = {count};\n"
            + SETUP
            + "return body.querySelectorAll('.notice-note').length;",
        )
        for count in (0, 2)
    ]
    assert notes == [0, 1]


@needs_node
def test_the_trash_follows_the_language_only_while_its_page_is_open():
    shown = dom_run(
        ("components", "trash-page.js"),
        """
        const heard = [];
        const hear = document.addEventListener.bind(document);
        document.addEventListener = (type, fn, options) => { heard.push([type, Boolean(options?.signal)]); hear(type, fn, options); };
globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => ({ projects: [], busy: null }) });
        const page = document.createElement("div");
        const body = document.createElement("div");
        body.setAttribute("data-trash-body", "");
        page.append(body);
        document.body.append(page);
        await mod.showTrash(page, new AbortController().signal);

        return heard.filter(([type]) => type === "cl:language");
        """,
    )
    assert shown == [["cl:language", True]]


@needs_node
def test_the_badge_of_the_tab_shows_the_count_without_drawing_the_tab():
    shown = dom_run(
        ("components", "trash-page.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const body = { projects: [{ id: "a" }, { id: "b" }] };
          return { ok: true, status: 200, headers: new Headers(), json: async () => body };
        };
        const page = document.createElement("div");
        const badge = document.createElement("span");
        badge.setAttribute("data-trash-count", "");
        badge.hidden = true;
        const body = document.createElement("div");
        body.setAttribute("data-trash-body", "");
        page.append(badge, body);
        await mod.showTrashCount(page);
        return [badge.textContent, badge.hidden, asked, body.children.length];
        """,
    )
    assert shown == ["2", False, ["/api/trash"], 0]


@needs_node
def test_the_not_found_page_links_to_the_trash_only_for_a_project_that_is_in_it():
    shown = dom_run(
        ("components", "trash-page.js"),
        """
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(), json: async () => ({ projects: [{ id: "c1", project_id: "p0002", name: "Parts" }] }) });
        const link = document.createElement("a");
        await mod.offerTrash(link, "p0002");
        const deleted = link.hidden;
        await mod.offerTrash(link, "p9999");
        return [deleted, link.hidden];
        """,
    )
    assert shown == [False, True]


@needs_node
def test_a_trash_that_cannot_be_read_offers_try_again_that_reads_it_again():
    shown = dom_run(
        ("components", "trash-page.js"),
        """
        let down = true;
        globalThis.fetch = async (url) => {
          if (down) throw new TypeError("network");
          const body = String(url) === "/api/trash" ? { projects: [] } : { busy: null };
          return { ok: true, status: 200, headers: new Headers(), json: async () => body };
        };
        const region = document.createElement("div");
        region.id = "toasts";
        const page = document.createElement("div");
        page.className = "view-page";
        const body = document.createElement("div");
        body.setAttribute("data-trash-body", "");
        page.append(body);
        document.body.append(region, page);
        await mod.showTrash(page);
        const failed = body.querySelectorAll("button").map((b) => b.textContent);
        down = false;
        body.querySelector("button").click();
        for (let i = 0; i < 6; i += 1) await tick();
        return { failed, after: body.querySelectorAll("[role=alert]").length };
        """,
    )
    assert shown == {"failed": ["ui.retry"], "after": 0}
