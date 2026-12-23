from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-classes.js")


@needs_node
def test_add_class_posts_the_name_and_adds_the_class_to_every_list_of_the_screen():
    shown = dom_run(
        MODULE,
        """
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
globalThis.fetch = async (url, init) => {
  requests.push({ url, body: JSON.parse(init.body) });
  return { ok: true, status: 201, json: async () => ({ id: "c9", name: "Ice", color: "#0000ff" }),
    headers: new Headers() };
};
const lists = [];
const list = (name) => ({ setClasses: (classes) => lists.push([name, classes.length]) });
const s = { base: "/api/projects/p1", classes: [{ id: "c1" }], byId: new Map(), picker: list("picker"),
  queue: list("queue"), filters: list("filters"), progress: list("progress") };
const made = await mod.addClass(s, "Ice");
return { made: made.id, request: requests[0], known: s.byId.has("c9"), size: s.classes.length,
  lists: lists.sort(), toasts: toasts.querySelectorAll(".toast-message").map((n) => n.textContent.trim()) };
""",
    )

    assert shown["made"] == "c9" and shown["known"] is True and shown["size"] == 2
    assert shown["request"] == {"url": "/api/projects/p1/classes", "body": {"name": "Ice"}}
    assert shown["lists"] == [["filters", 2], ["picker", 2], ["progress", 2], ["queue", 2]]
    assert len(shown["toasts"]) == 1 and "ui.label.class_created" in shown["toasts"][0]
