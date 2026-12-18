from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-move.js")

SETUP = """
const calls = [];
let respond = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = respond(path, init);
  return { status: 200, ok: true, headers: { get: () => null }, json: async () => out };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const classes = [
  { id: "a", name: "Alpha", color: "#ff0000" },
  { id: "b", name: "Beta", color: "#00ff00" },
  { id: "c", name: "Gamma", color: "#0000ff" },
];
const dialog = () => document.body.querySelector("dialog");
const done = [];
const start = (over = {}) => mod.chooseClassToMoveTo({
  projectId: "p1", from: classes[0], count: 3, classes, counts: { b: 2 }, onDone: () => done.push(true),
    ...over,
});
const pickBeta = async () => {
  dialog().querySelector('.picker-option[data-id="b"]').click();
  await tick();
  await tick();
};
const toastKinds = () => [...region.querySelectorAll(".toast")].map((n) => n.className);
"""


@needs_node
def test_the_dialog_offers_every_class_except_the_one_being_moved_from():
    script = (
        SETUP
        + """
    start();
    return {
      options: [...dialog().querySelectorAll(".picker-option")].map((o) => o.dataset.id),
      title: dialog().querySelector(".dialog-title").textContent,
      label: dialog().querySelector(".picker-option").getAttribute("aria-label"),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"options": ["b", "c"], "title": "ui.class.move_title", "label": "ui.class.move_as"}


@needs_node
def test_picking_a_target_labels_all_the_images_of_the_class_in_one_bulk_call():
    script = (
        SETUP
        + """
    respond = (path) => (path.includes("/labels/bulk")
      ? { updated: ["i1", "i2", "i3"], failed: [] }
      : { total: 3, items: [{ id: "i1" }, { id: "i2" }, { id: "i3" }] });
    start();
    await pickBeta();
    return { calls, done, toasts: toastKinds() };
    """
    )
    found = dom_run(MODULE, script)
    listing, bulk = found["calls"]
    assert listing["path"] == (
        "/api/projects/p1/images?state=all&class_id=a&type=classification&offset=0&limit=500"
    )
    assert bulk == {
        "path": "/api/projects/p1/types/classification/labels/bulk",
        "method": "POST",
        "body": {"image_ids": ["i1", "i2", "i3"], "class_id": "b"},
    }
    assert found["done"] == [True]
    assert found["toasts"] == ["toast toast-ok"]


@needs_node
def test_a_class_with_more_images_than_one_page_is_read_page_by_page_and_its_boxes_are_moved():
    script = (
        SETUP
        + """
    const ids = Array.from({ length: 501 }, (_, i) => `i${i}`);
    respond = (path) => {
      if (path.includes("/labels/move")) return { updated: ids, failed: [], objects: 600 };
      const offset = Number(new URL(path, "http://x").searchParams.get("offset"));
      return { total: 501, items: ids.slice(offset, offset + 500).map((id) => ({ id })) };
    };
    start({ type: "detection" });
    await pickBeta();
    return {
      offsets: calls.filter((c) => c.method === "GET").map((c) => new URL(c.path,
        "http://x").searchParams.get("offset")),
      types: calls.filter((c) => c.method === "GET").map((c) => new URL(c.path,
        "http://x").searchParams.get("type")),
      bulkPath: calls.at(-1).path, sent: calls.at(-1).body.image_ids.length,
      from: calls.at(-1).body.from_class_id,
      toast: region.querySelector(".toast-text, .toast")?.textContent.replace("ui.toast.ok ", ""),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["offsets"] == ["0", "500"]
    assert found["types"] == ["detection", "detection"]
    assert found["bulkPath"] == "/api/projects/p1/types/detection/labels/move"  # the boxes take the class
    assert (found["sent"], found["from"], found["toast"]) == (501, "a", "ui.class.moved_boxes")


@needs_node
def test_a_type_of_objects_names_its_boxes_or_shapes_in_the_dialog():
    script = (
        SETUP
        + """
    start({ type: "segmentation" });
    return [dialog().querySelector(".dialog-title").textContent,
      dialog().querySelector(".picker-option").getAttribute("aria-label")];
    """
    )
    assert dom_run(MODULE, script) == ["ui.class.move_title_shapes", "ui.class.move_to"]


@needs_node
def test_images_the_server_refused_are_reported_as_an_error_toast_beside_the_success_one():
    script = (
        SETUP
        + """
    respond = (path) => (path.includes("/labels/bulk")
      ? { updated: ["i1"], failed: ["i2"] }
      : { total: 2, items: [{ id: "i1" }, { id: "i2" }] });
    start();
    await pickBeta();
    return { toasts: toastKinds(), done };
    """
    )
    assert dom_run(MODULE, script) == {"toasts": ["toast toast-ok", "toast toast-error"], "done": [True]}


@needs_node
def test_a_class_with_no_images_sends_no_bulk_call_and_still_finishes():
    script = (
        SETUP
        + """
    respond = () => ({ total: 0, items: [] });
    start();
    await pickBeta();
    return { paths: calls.map((c) => c.method), toasts: toastKinds(), done };
    """
    )
    assert dom_run(MODULE, script) == {"paths": ["GET"], "toasts": [], "done": [True]}


@needs_node
def test_a_failed_request_shows_an_error_and_the_target_is_still_remembered_as_recent():
    script = (
        SETUP
        + """
    respond = () => { throw new Error("offline"); };
    start();
    await pickBeta();
    return { toasts: toastKinds(), done, recent: localStorage.getItem("cl.recent_p1") };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"toasts": ["toast toast-error"], "done": [True], "recent": '["b"]'}
