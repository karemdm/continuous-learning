from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "curation", "curation-actions.js")

SETUP = """
const calls = [];
const makeHooks = (ids) => ({
  ids: () => ids,
  grid: { selectedIds: () => ids, selectAll: () => calls.push("selectAll") },
  reload: () => calls.push("reload"),
  clear: () => calls.push("clear"),
  view: () => calls.push("view"),
  saveRegion: () => calls.push("saveRegion"),
});
const bar = (check, ids, type = "classification") => {
  const s = { check, project: { id: "p", type }, ids, classes: [] };
  const made = mod.createActionBar(s, makeHooks(ids));
  made.paint();
  return made.element;
};
const rootText = (node) => node.children.map((child) => child.textContent);
"""


@needs_node
def test_the_action_bar_is_label_view_role_more_and_exclude_and_stays_hidden_with_nothing_selected():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const full = bar("leaks", ["a", "b"]);
        const empty = bar("leaks", []);
        const classes = full.children.map((child) => child.className.split(" ").pop());
        const kinds = full.children.map((child) => child.classList.contains("btn-primary"));
        return {
          classes,
          hiddenFull: full.hidden,
          hiddenEmpty: empty.hidden,
          primary: kinds,
          label: full.children[1].textContent,
          exclude: full.querySelector(".cur-bar-exclude .btn").getAttribute("title"),
          danger: full.querySelector(".cur-bar-exclude .btn").classList.contains("btn-danger"),
          helps: full.querySelectorAll(".btn").map((b) => b.getAttribute("title")),
          objects: ["detection", "segmentation"].map(
            (type) => bar("leaks", ["a"], type).children[1].textContent,
          ),
        };
        """,
    )
    assert shown["hiddenFull"] is False and shown["hiddenEmpty"] is True
    assert shown["classes"][:3] == ["cur-clear", "btn-primary", "btn-secondary"]
    assert shown["primary"][:3] == [False, True, False]
    assert shown["label"] == "ui.curation.label_n"
    assert shown["exclude"] == "ui.curation.bar.exclude_help" and shown["danger"] is True
    assert "ui.curation.bar.label_help" in shown["helps"]
    assert "ui.curation.label_n" not in shown["objects"]


@needs_node
def test_the_bar_menus_follow_the_primary_action_and_the_clear_and_view_buttons_call_their_hooks():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const element = bar("leaks", ["a", "b"]);
        const menus = element.querySelectorAll(".cur-bar-popover");
        const order = element.children.map((child) => child.classList.contains("cur-bar-popover")
          ? child.className.split(" ").pop() : child.textContent || child.className);
        element.querySelector(".cur-clear").click();
        element.querySelectorAll(".btn-secondary").find((b) => b.children.length === 2).click();
        return { order, calls, menus: menus.length };
        """,
    )
    names = [name for name in shown["order"] if name.startswith("cur-bar-")]
    assert names == ["cur-bar-role", "cur-bar-more", "cur-bar-exclude", "cur-bar-sheet"]
    assert shown["calls"] == ["clear", "view"]


@needs_node
def test_the_restore_button_shows_only_in_the_excluded_check_and_restores_the_selection_count():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const plain = bar("leaks", ["a"]);
        const excluded = bar("excluded", ["a", "b", "c"]);
        return {
          plain: plain.querySelectorAll(".cur-restore").length,
          excluded: excluded.querySelectorAll(".cur-restore").length,
          restoreText: excluded.querySelector(".cur-restore").textContent,
        };
        """,
    )
    assert shown == {"plain": 0, "excluded": 1, "restoreText": "ui.curation.restore_n"}


@needs_node
def test_the_phone_menu_holds_role_more_and_exclude_and_the_clear_button_is_part_of_the_bar():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const element = bar("excluded", ["a", "b"]);
        const sheet = element.querySelector(".cur-bar-sheet");
        const button = sheet.querySelector("button");
        button.click();
        await tick();
        const panel = sheet.querySelector(".cur-bar-panel");
        return {
          sheet: Boolean(sheet),
          label: button.getAttribute("aria-label"),
          items: panel.querySelectorAll(".popover-item").map((item) => item.textContent),
          danger: panel.querySelectorAll(".menu-item-danger").length,
        };
        """,
    )
    assert shown["label"] == "ui.curation.bar.more_actions"
    items = " ".join(shown["items"])
    for key in ("teach_with", "keep_measure", "send_review", "show_images", "restore_n"):
        assert f"ui.curation.{key}" in items
    assert shown["danger"] == 5


def test_the_action_names_read_the_same_in_curation_and_in_images():
    pt, en = texts("pt"), texts("en")
    for words in (pt, en):
        assert words["ui.curation.teach_with"] == words["ui.reference.promote.confirm"]
    assert (pt["ui.curation.bar.role"], pt["ui.curation.bar.more"]) == ("Papel", "Mais")
    assert pt["ui.curation.label_n.other"] == "Rotular {count}"
    assert en["ui.curation.show_images"] == "Open in Images"
    assert pt["ui.curation.bar.more_actions"] == "Mais ações"
    assert en["ui.curation.bar.view_short"] == "View"
    assert not [key for key, text in pt.items() if key.startswith("ui.curation") and "exclu" in text.lower()]


@needs_node
def test_a_bar_without_a_view_hook_has_no_view_button():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const s = { check: "leaks", project: { id: "p", type: "detection" }, ids: ["a"], classes: [] };
        const { view, ...hooks } = makeHooks(["a"]);
        const made = mod.createActionBar(s, hooks);
        made.paint();
        return made.element.querySelectorAll(".cur-view-long").length;
        """,
    )
    assert shown == 0


@needs_node
def test_open_in_images_puts_the_ids_in_the_address_or_a_kept_selection_when_they_are_too_many():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const posted = [];
        const toasts = document.createElement("div");
        toasts.id = "toasts";
        document.body.append(toasts);
        globalThis.location = { hash: "" };
        globalThis.fetch = async (url, init) => {
          posted.push([init.method, String(url), JSON.parse(init.body).ids.length]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ id: "selection" }) };
        };
        const many = Array.from({ length: 501 }, (_, n) => `i${n}`);
        const counts = { taught: 0, measure: 0, unlabeled: 0, suggested: 0, classes: [], tasks: {} };
        const open = async (ids, chosen, task = null) => {
          const s = {
            check: "leaks", project: { id: "p", type: "classification" }, ids, classes: [], task,
            summary: { ...counts, count: ids.length }, regionNext: 7,
            regions: [{ id: "r1", ids: [...many, "gone"], count: many.length }],
            map: { m: { chosenRegions: new Set(chosen), data: null } },
          };
          const made = mod.createActionBar(s, makeHooks(ids));
          made.paint();
          made.element.querySelector(".cur-bar-more .btn").click();
          const items = made.element.querySelectorAll(".cur-bar-more button");
          items.find((b) => b.textContent.includes("ui.curation.show_images")).click();
          await new Promise((done) => setTimeout(done, 0));
          return decodeURIComponent(location.hash);
        };
        const few = await open(["a", "b"], []);
        const chosen = await open(many, ["r1"]);
        const scoped = await open(many, ["r1"], 2);
        const fresh = await open(many, []);
        const saved = toasts.querySelectorAll(".toast-message").length;
        return { few, chosen, scoped, fresh, posted, toasts: saved };
        """,
    )
    assert shown["few"] == "#/p/p/data?ids=a,b&from=curation"
    assert shown["chosen"] == "#/p/p/data?region=r1"
    assert shown["scoped"] == shown["fresh"] == "#/p/p/data?region=selection"
    assert shown["posted"] == [["PUT", "/api/projects/p/curation/regions/selection", 501]] * 2
    assert shown["toasts"] == 0  # no region is saved


@needs_node
def test_moving_images_to_the_trash_says_how_many_and_its_undo_brings_them_back():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const posted = [];
        const toasts = document.createElement("div");
        toasts.id = "toasts";
        document.body.append(toasts);
        globalThis.fetch = async (url, init) => {
          posted.push(String(url));
          const ids = JSON.parse(init.body).ids;
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ ids }) };
        };
        let done = 0;
        await mod.trashNow({ project: { id: "p" } }, ["a", "b"], () => { done += 1; });
        const message = toasts.querySelector(".toast-message").textContent;
        toasts.querySelector(".toast button").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { posted, message, done };
        """,
    )
    assert shown["posted"] == ["/api/projects/p/images/trash", "/api/projects/p/images/trash/restore"]
    assert shown["message"].endswith("ui.data.trash.moved")
    assert shown["done"] == 2  # read again after the move and after the undo
