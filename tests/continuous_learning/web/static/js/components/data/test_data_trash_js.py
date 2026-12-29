# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-trash.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastText = () => toasts.textContent;
const requests = [];
let trash = [{ id: "i1", name: "a.png" }, { id: "i2", name: "b.png" }, { id: "i3", name: "c.png" }];
let refuse = false;
const answer = (ok, status, data) => ({ ok, status, json: async () => data, headers: new Headers() });
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  if (refuse) {
    return answer(false, 409, { code: "job_running", params: {}, detail: "A job is running" });
  }
  if (init.method === "POST") {
    const ids = body.ids ?? trash.map((item) => item.id);
    trash = trash.filter((item) => !ids.includes(item.id));
    return answer(true, 200, { ids });
  }
  const query = new URL(String(url), "http://x").searchParams;
  const from = Number(query.get("offset") ?? 0);
  return answer(true, 200, { items: trash.slice(from, from + Number(query.get("limit") ?? 500)), total: trash.length });
};
const changed = [];
const s = { project: { id: "p1" } };
const dialog = () => document.querySelector("dialog");
const button = (label) => dialog().querySelectorAll("button").find((b) => b.textContent === label);
const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };
const rows = () => dialog().querySelectorAll(".trash-item");
const tick_box = (index, on = true) => {
  const box = rows()[index].querySelector("input");
  box.checked = on;
  box.dispatchEvent(new Event("change", { bubbles: true }));
};
const failure = () => dialog().querySelector(".field-error").textContent;
const posts = () => requests.filter((r) => r.method === "POST");
"""


@needs_node
def test_the_trash_dialog_lists_the_trashed_images_with_their_thumbnails_and_the_count():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        const items = rows().map((row) => ({ name: row.querySelector(".trash-name").textContent,
                                              src: row.querySelector("img").getAttribute("src"),
                                              ticked: row.querySelector("input").checked }));
        return { title: dialog().querySelector(".dialog-title").textContent, items,
                 summary: dialog().querySelector("[role=status]").textContent, url: requests[0].url };
        """,
    )
    assert shown["title"] == "ui.data.trash.title"
    assert shown["url"] == "/api/projects/p1/images/trash?offset=0&limit=100"
    assert shown["summary"] == "ui.data.trash.count"
    assert [item["name"] for item in shown["items"]] == ["a.png", "b.png", "c.png"]
    assert shown["items"][0]["src"] == "/api/images/i1/thumb"
    assert not any(item["ticked"] for item in shown["items"])


@needs_node
def test_an_empty_trash_says_there_is_nothing_in_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        trash = [];
        await mod.openTrash(s, () => {});
        return { summary: dialog().querySelector("[role=status]").textContent, rows: rows().length };
        """,
    )
    assert shown == {"summary": "ui.data.trash.none", "rows": 0}


@needs_node
def test_restore_and_delete_are_off_until_an_image_is_ticked_and_hidden_while_the_trash_is_empty():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const both = ["ui.data.trash.restore", "ui.data.trash.delete"];
        const state = () => both.map((label) => [button(label).disabled, button(label).hidden]);
        await mod.openTrash(s, () => changed.push(1));
        await settle();
        const none = state();
        tick_box(1);
        await settle();
        const one = state();
        tick_box(1, false);
        await settle();
        const again = state();
        trash = [];
        document.querySelector("dialog").remove();
        await mod.openTrash(s, () => {});
        await settle();
        return { none, one, again, empty: state() };
        """,
    )
    assert shown == {
        "none": [[True, False], [True, False]],
        "one": [[False, False], [False, False]],
        "again": [[True, False], [True, False]],
        "empty": [[True, True], [True, True]],
    }


@needs_node
def test_restoring_the_ticked_images_sends_their_ids_reads_the_list_again_and_tells_the_page():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        tick_box(0);
        tick_box(2);
        button("ui.data.trash.restore").click();
        await settle();
        return { post: posts()[0], names: rows().map((r) => r.querySelector(".trash-name").textContent),
                 changed: changed.length, toast: toastText(), open: dialog().open, error: failure() };
        """,
    )
    assert shown["post"] == {
        "url": "/api/projects/p1/images/trash/restore",
        "method": "POST",
        "body": {"ids": ["i1", "i3"]},
    }
    assert shown["names"] == ["b.png"]
    assert shown["changed"] == 1 and shown["open"] is True and shown["error"] == ""
    assert "ui.data.trash.restored" in shown["toast"]


@needs_node
def test_restoring_the_last_images_closes_the_dialog_instead_of_leaving_an_empty_trash():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        const all = dialog().querySelector(".trash-all-box");
        all.checked = true;
        all.dispatchEvent(new Event("change", { bubbles: true }));
        button("ui.data.trash.restore").click();
        await settle();
        return { open: dialog()?.open ?? false, changed: changed.length, toast: toastText() };
        """,
    )
    assert shown["open"] is False and shown["changed"] == 1
    assert "ui.data.trash.restored" in shown["toast"]


@needs_node
def test_select_all_ticks_every_image_and_deleting_them_all_empties_the_whole_trash():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        tick_box(1);
        const one = dialog().querySelector("[role=status]").textContent;
        button("ui.data.trash.delete").click();
        await settle();
        button("ui.trash.delete").click();
        await settle();
        const forGood = { post: posts()[0],
          names: rows().map((r) => r.querySelector(".trash-name").textContent) };
        const all = dialog().querySelector(".trash-all-box");
        all.checked = true;
        all.dispatchEvent(new Event("change", { bubbles: true }));
        const ticked = rows().map((r) => r.querySelector("input").hasAttribute("checked"));
        button("ui.data.trash.delete").click();
        await settle();
        button("ui.trash.delete").click();
        await settle();
        return { one, forGood, ticked, empty: posts()[1], changed: changed.length, open: dialog()?.open ?? false };
        """,
    )
    assert shown["one"] == "ui.data.trash.count ui.data.trash.selected"
    assert shown["forGood"]["post"]["body"] == {"ids": ["i2"]}
    assert shown["forGood"]["post"]["url"] == "/api/projects/p1/images/trash/empty"
    assert shown["forGood"]["names"] == ["a.png", "c.png"]
    assert shown["ticked"] == [True, True]
    assert shown["empty"]["body"] == {}  # every image ticked: the images past the list go too
    assert (
        shown["changed"] == 2 and shown["open"] is False
    )  # the trash is empty: the dialog does not stay on it


@needs_node
def test_a_refused_change_is_written_in_the_dialog_and_leaves_the_page_alone():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        tick_box(0);
        refuse = true;
        button("ui.data.trash.restore").click();
        await settle();
        return { error: failure(), changed: changed.length, rows: rows().length, open: dialog().open,
                 toast: toastText() };
        """,
    )
    assert shown["error"] != ""
    assert shown["changed"] == 0 and shown["rows"] == 3 and shown["open"] is True
    assert shown["toast"] == ""


@needs_node
def test_deleting_for_good_asks_first_with_the_count_and_cancel_brings_the_trash_back_with_its_ticks():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.openTrash(s, () => changed.push(1));
        tick_box(0);
        tick_box(1);
        button("ui.data.trash.delete").click();
        await settle();
        const ask = { title: dialog().querySelector(".dialog-title").textContent,
          text: dialog().querySelector(".dialog-body").textContent,
          focus: document.activeElement.textContent,
          danger: dialog().querySelector(".btn-danger").textContent, posts: posts().length };
        button("ui.close").click();
        await settle();
        return { ask, back: dialog().querySelector(".dialog-title").textContent,
          summary: dialog().querySelector("[role=status]").textContent, posts: posts().length };
        """,
    )
    assert shown["ask"]["title"] == "ui.data.trash.confirm.title"
    assert "ui.data.trash.confirm.what" in shown["ask"]["text"]
    assert "ui.trash.confirm.final" in shown["ask"]["text"]
    assert shown["ask"]["focus"] == "ui.close" and shown["ask"]["danger"] == "ui.trash.delete"
    assert shown["ask"]["posts"] == 0 and shown["posts"] == 0
    assert shown["back"] == "ui.data.trash.title"
    assert shown["summary"] == "ui.data.trash.count ui.data.trash.selected"


@needs_node
def test_the_trash_buttons_show_only_while_the_trash_holds_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const buttons = { "#data-trash": document.createElement("button"),
          "#data-empty-trash": document.createElement("button") };
        const page = { project: { id: "p1" }, signal: new AbortController().signal, q: (id) => buttons[id] };
        await mod.paintTrash(page);
        const withImages = Object.values(buttons).map((button) => button.hidden);
        const words = buttons["#data-empty-trash"].textContent;
        trash = [];
        await mod.paintTrash(page);
        const empty = Object.values(buttons).map((button) => button.hidden);
        return { withImages, words, empty, url: requests[0].url };
        """,
    )
    assert shown == {
        "withImages": [False, False],
        "words": "ui.data.trash.open_count",  # the empty page counts the images in the trash
        "empty": [True, True],
        "url": "/api/projects/p1/images/trash?limit=1",
    }


@needs_node
def test_a_long_trash_shows_pages_and_select_all_in_the_trash_restores_every_image_without_reading_them():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        trash = Array.from({ length: 250 }, (_, at) => ({ id: `i${at}`, name: `${at}.png` }));
        await mod.openTrash(s, () => changed.push(1));
        const pager = () => dialog().querySelector(".pager");
        const next = () => pager().querySelectorAll("button")[1];
        const first = { rows: rows().length, hidden: pager().hidden, every: dialog().querySelector(".btn-link").hidden };
        next().click();
        await settle();
        next().click();
        await settle();
        const last = { rows: rows().length, next: next().disabled, url: requests.at(-1).url };
        const all = dialog().querySelector(".trash-all-box");
        all.checked = true;
        all.dispatchEvent(new Event("change", { bubbles: true }));
        const offer = dialog().querySelector(".btn-link");
        const offered = !offer.hidden;
        offer.click();
        const summary = dialog().querySelector("[role=status]").textContent;
        button("ui.data.trash.restore").click();
        await settle();
        return { first, last, offered, summary, post: posts()[0].body, left: trash.length };
        """,
    )
    assert shown["first"] == {"rows": 100, "hidden": False, "every": True}
    assert shown["last"] == {
        "rows": 50,
        "next": True,
        "url": "/api/projects/p1/images/trash?offset=200&limit=100",
    }
    assert shown["offered"] and shown["summary"] == "ui.data.trash.count ui.data.trash.selected"
    assert shown["post"] == {} and shown["left"] == 0  # no ids: the whole trash comes back
