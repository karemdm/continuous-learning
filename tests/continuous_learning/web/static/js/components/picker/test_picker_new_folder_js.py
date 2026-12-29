# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "picker", "picker-new-folder.js")

MAKER = """
const posts = [];
globalThis.fetch = async (url, options = {}) => {
  const body = JSON.parse(options.body);
  posts.push(body);
  if (body.name === "taken") {
    return { ok: false, status: 409, json: async () => ({ code: "folder_exists", params: {} }), headers: new Headers() };
  }
  return { ok: true, status: 201, json: async () => ({ path: `/data/${body.name}` }), headers: new Headers() };
};
const went = [];
const s = { id: "p", data: { path: "/data" }, note: document.createElement("p"), choose: document.createElement("button"), go: async (path) => went.push(path) };
const made = mod.createNewFolder(s);
document.body.append(made.button, made.form);
const press = (key) => s.name.dispatchEvent(Object.assign(new Event("keydown", { bubbles: true, cancelable: true }), { key }));
"""


@needs_node
def test_new_folder_makes_the_folder_in_the_folder_shown_and_opens_it():
    shown = dom_run(
        MODULE,
        MAKER
        + """
        made.button.click();
        const opened = [made.form.hidden, document.activeElement === s.name, made.button.getAttribute("aria-expanded")];
        s.name.value = "taken";
        press("Enter");
        await tick();
        await tick();
        const refused = [made.form.hidden, document.querySelector("#p-new-error").textContent, s.name.getAttribute("aria-invalid")];
        s.name.value = " run 1 ";
        made.form.querySelector(".btn-primary").click();
        await tick();
        await tick();
        return { opened, refused, after: [made.form.hidden, s.note.textContent, document.activeElement === s.choose], went, posts };
        """,
    )
    assert shown["opened"] == [False, True, "true"]
    assert (
        shown["refused"][0] is False
        and "folder_exists" in shown["refused"][1]
        and shown["refused"][2] == "true"
    )
    assert shown["after"] == [True, "ui.browse.created", True] and shown["went"] == ["/data/run 1"]
    assert shown["posts"] == [{"parent": "/data", "name": "taken"}, {"parent": "/data", "name": "run 1"}]


@needs_node
def test_escape_closes_only_the_form_and_an_empty_name_is_not_sent():
    shown = dom_run(
        MODULE,
        MAKER
        + """
        made.button.click();
        press("Enter");
        const empty = document.querySelector("#p-new-error").textContent;
        let reached = false;
        document.body.addEventListener("keydown", () => (reached = true));
        press("Escape");
        return { empty, reached, hidden: made.form.hidden, focused: document.activeElement === made.button, posts: posts.length, buttons: [...made.form.querySelectorAll("button")].map((b) => b.className) };
        """,
    )
    assert shown == {
        "empty": "ui.browse.new_name_empty",
        "reached": False,
        "hidden": True,
        "focused": True,
        "posts": 0,
        "buttons": ["btn btn-secondary btn-sm", "btn btn-primary btn-sm"],
    }
