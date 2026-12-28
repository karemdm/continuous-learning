from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "regions-actions.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const colors = Array.from({ length: 12 }, (_, i) => `#0000${(i + 16).toString(16).toUpperCase()}`);
let tokens = (name) => (name.startsWith("--class-") ? colors[Number(name.slice(8)) - 1] : "#101010");
let probe = "";
globalThis.getComputedStyle = () => ({ getPropertyValue: (name) => tokens(name), color: probe });
const requests = [];
let tagNames = ["Cats"];
let refuse = null;
const answer = (ok, status, data) => ({ ok, status, json: async () => data, headers: new Headers() });
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  if (refuse !== null) {
    return answer(false, 409, { code: "refused", params: {}, detail: refuse });
  }
  if (String(url).endsWith("/tags")) return answer(true, 200, { tags: tagNames.map((name) => ({ name })) });
  if (String(url).endsWith("/tags/add")) return answer(true, 200, { ids: body.ids });
  if (init.method === "DELETE") return answer(true, 200, { id: "r1", name: "Old" });
  return answer(true, 200, { id: "r1", name: body?.name ?? "Region" });
};
const done = [];
const onDone = () => done.push(1);
const toastTexts = () => toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim());
const dialog = () => document.querySelector("dialog");
const press = (label) => dialog().querySelectorAll("button").find((b) => b.textContent === label).click();
const settle = async () => { for (let i = 0; i < 8; i++) { await tick(); } };
const cleared = [];
const s = {
  project: { id: "p1", type: "detection" }, task: 2, regionNext: 3, ids: ["a", "b"], draftIds: ["a"],
  map: {
    clearDraft: () => cleared.push(1),
    m: { data: { layout: "umap", ids: ["a", "b", "c"], x: [0, 1, 5], y: [0, 1, 5] },
         draft: { kind: "box", points: [[0, 0], [2, 2]] },
         editing: { kind: "box", polygon: [[-1, -1], [2, -1], [2, 2], [-1, 2]] } },
  },
};
const region = { id: "r1", name: "Old", ids: ["a", "b"], count: 2 };
const sent = () => requests.filter((r) => r.method !== "GET");
"""


@needs_node
def test_a_new_region_takes_a_numbered_name_and_the_class_colours_in_turn():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const first = mod.defaultRegionColor({ regionNext: 1 });
        const wrap = mod.defaultRegionColor({ regionNext: 14 });
        tokens = () => "rgb(1, 2, 3)";
        probe = "rgb(1, 2, 3)";
        const none = mod.defaultRegionColor(s);
        return { name: mod.defaultRegionName(s), first, wrap, none, expected: colors };
        """,
    )
    assert shown["name"] == "ui.curation.region.default_name"
    assert shown["first"] == shown["expected"][0].lower()
    assert shown["wrap"] == shown["expected"][1].lower()
    assert shown["none"] is None


@needs_node
def test_saving_a_drawn_draft_sends_its_shape_and_images_and_then_clears_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.saveDraft(s, "  Cluster A  ", onDone);
        const first = sent()[0];
        await mod.saveDraft(s, "   ", onDone);
        return { first, second: sent()[1].body.name, cleared: cleared.length, done: done.length,
                 toast: toastTexts()[0] };
        """,
    )
    assert shown["first"]["method"] == "POST"
    assert shown["first"]["url"] == "/api/projects/p1/curation/regions"
    body = shown["first"]["body"]
    assert body["name"] == "Cluster A"
    assert body["ids"] == ["a"]
    assert body["shape"] == {"kind": "box", "points": [[0, 0], [2, 2]]}
    assert (body["layout"], body["task"], body["type"]) == ("umap", 2, "detection")
    assert shown["second"] == "ui.curation.region.default_name"
    assert shown["cleared"] == shown["done"] == 2
    assert shown["toast"].endswith("ui.curation.region.saved")


@needs_node
def test_a_refused_save_shows_the_reason_and_keeps_the_draft():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        refuse = "Too many images";
        await mod.saveDraft(s, "x", onDone);
        await mod.saveSelection(s, onDone);
        return { toasts: toastTexts(), cleared: cleared.length, done: done.length };
        """,
    )
    assert shown["toasts"] == ["ui.toast.error Too many images"] * 2
    assert shown["cleared"] == shown["done"] == 0


@needs_node
def test_saving_the_selection_sends_the_ids_without_a_drawn_shape():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.saveSelection(s, onDone);
        return { body: sent()[0].body, done: done.length };
        """,
    )
    assert shown["body"]["ids"] == ["a", "b"]
    assert "shape" not in shown["body"]
    assert shown["body"]["layout"] == "umap"
    assert shown["done"] == 1


@needs_node
def test_saving_a_part_of_the_selection_sends_only_those_ids_and_gives_the_region():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const saved = await mod.saveSelection(s, onDone, ["b"]);
        return { ids: sent()[0].body.ids, saved: saved !== null };
        """,
    )
    assert shown == {"ids": ["b"], "saved": True}


@needs_node
def test_renaming_sends_the_typed_name_and_a_refusal_keeps_the_dialog_open():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.renameRegion(s, region, onDone);
        dialog().querySelector("input").value = "Fresh";
        refuse = "Name taken";
        press("ui.curation.region.rename");
        await settle();
        const failure = dialog().querySelector(".field-error").textContent;
        const stillOpen = dialog().open;
        refuse = null;
        press("ui.curation.region.rename");
        await settle();
        return { failure, stillOpen, bodies: sent().map((r) => r.body), url: sent()[0].url,
                 done: done.length };
        """,
    )
    assert shown["failure"] == "Name taken"
    assert shown["stillOpen"] is True
    assert shown["bodies"] == [{"name": "Fresh"}, {"name": "Fresh"}]
    assert shown["url"] == "/api/projects/p1/curation/regions/r1"
    assert shown["done"] == 1


@needs_node
def test_recolouring_and_redrawing_patch_the_region_and_redraw_uses_the_hull_of_its_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.recolorRegion(s, region, "#112233", onDone);
        await mod.redrawRegion(s, region, onDone);
        return { color: sent()[0].body, redraw: sent()[1].body, done: done.length, toast: toastTexts() };
        """,
    )
    assert shown["color"] == {"color": "#112233"}
    assert shown["redraw"]["layout"] == "umap"
    assert shown["redraw"]["shape"]["kind"] == "hull"
    assert sorted(map(tuple, shown["redraw"]["shape"]["points"])) == [(0, 0), (1, 1)]
    assert shown["done"] == 2
    assert shown["toast"] == ["ui.toast.ok ui.curation.region.redrawn"]


@needs_node
def test_applying_a_reshaped_outline_asks_first_and_saves_the_images_inside_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.applyEdit(s, region, onDone);
        const asked = { title: dialog().querySelector(".dialog-title").textContent, sent: sent().length };
        press("ui.curation.region.apply");
        await settle();
        return { asked, body: sent()[0].body, done: done.length };
        """,
    )
    assert shown["asked"] == {"title": "ui.curation.region.apply_title", "sent": 0}
    assert shown["body"]["ids"] == ["a", "b"]
    assert shown["body"]["shape"] == {"kind": "box", "points": [[-1, -1], [2, 2]]}
    assert shown["done"] == 1


@needs_node
def test_deleting_a_region_offers_an_undo_that_puts_the_same_region_back():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.removeRegion(s, region, onDone);
        const afterDelete = { done: done.length, toast: toastTexts()[0] };
        toasts.querySelectorAll("button").find((b) => b.textContent === "ui.curation.region.undo").click();
        await settle();
        return { afterDelete, sent: sent().map((r) => [r.method, r.url, r.body]), done: done.length };
        """,
    )
    assert shown["afterDelete"]["done"] == 1
    assert shown["sent"][0][:2] == ["DELETE", "/api/projects/p1/curation/regions/r1"]
    assert shown["sent"][1] == [
        "POST",
        "/api/projects/p1/curation/regions/restore",
        {"id": "r1", "name": "Old"},
    ]
    assert shown["done"] == 2


@needs_node
def test_making_a_tag_refuses_a_name_that_exists_in_any_case_and_otherwise_tags_the_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.makeTag(s, region, onDone);
        dialog().querySelector("input").value = " cATs ";
        press("ui.curation.region.tag_make");
        await settle();
        const failure = dialog().querySelector(".field-error").textContent;
        const before = sent().length;
        dialog().querySelector("input").value = "Birds";
        press("ui.curation.region.tag_make");
        await settle();
        return { failure, before, sent: sent().map((r) => [r.method, r.url, r.body]), done: done.length,
                 toast: toastTexts().at(-1) };
        """,
    )
    assert shown["failure"] == "ui.curation.region.tag_exists"
    assert shown["before"] == 0
    assert shown["sent"][0] == [
        "POST",
        "/api/projects/p1/tags/add",
        {"ids": ["a", "b"], "tag": "Birds"},
    ]
    assert shown["sent"][1][1:] == ["/api/projects/p1/curation/regions/r1", {"tag": "Birds"}]
    assert shown["done"] == 1
    assert shown["toast"].endswith("ui.curation.region.tag_done")


@needs_node
def test_a_tag_on_the_selection_shows_the_words_given_and_enter_tags_the_images_without_a_region():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const words = { title: "Title", body: "Body", label: "Go" };
        let tagged = null;
        mod.askTag(s, ["a", "c"], words, (name) => { tagged = name; });
        const input = dialog().querySelector("input");
        const shownWords = [dialog().querySelector(".form p").textContent, input.value,
                            dialog().querySelectorAll("button").map((b) => b.textContent).includes("Go")];
        input.value = "Birds";
        dialog().setAttribute("open", "");  // the stub keeps open as a property only
        input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" }));
        await settle();
        return { shownWords, tagged, sent: sent().map((r) => [r.method, r.url, r.body]) };
        """,
    )
    assert shown["shownWords"] == ["Body", "", True]
    assert shown["tagged"] == "Birds"
    assert shown["sent"] == [["POST", "/api/projects/p1/tags/add", {"ids": ["a", "c"], "tag": "Birds"}]]


@needs_node
def test_enter_in_the_rename_field_renames_the_region():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.renameRegion(s, region, onDone);
        const input = dialog().querySelector("input");
        input.value = "Fresh";
        dialog().setAttribute("open", "");  // the stub keeps open as a property only
        input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" }));
        await settle();
        return { bodies: sent().map((r) => r.body), done: done.length };
        """,
    )
    assert shown["bodies"] == [{"name": "Fresh"}]
    assert shown["done"] == 1
