# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "suggest-new.js")

SETUP = """
const toasts = document.createElement("div");
toasts.setAttribute("id", "toasts");
document.body.append(toasts);
const requests = [];
let unseen = 5;  // the images to label without a rejected suggestion (to_label counts them too)
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method ?? "GET", String(url)]);
  const body = String(url).endsWith("/labels/summary") ? { suggestions: { to_label: 9, unseen } } : String(url).endsWith("/models") ? { models: [card], current: 1 } : { id: "j1" };
  return { ok: true, status: 200, headers: new Headers(), json: async () => body };
};
const card = { number: 1, type: "classification", artefact: { kind: "head" } };
const base = "/api/projects/p0001/types/classification";
"""


@needs_node
def test_the_unseen_images_wait_for_the_version_that_writes_the_suggestions_when_it_answers():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const found = await mod.readUnseen(base, { models: [card], current: 1 });
        const none = await mod.readUnseen(base, { models: [card], current: null, suggesting: null });
        const live = await mod.readUnseen(base, { models: [card], current: null, suggesting: 1 });
        const memory = await mod.readUnseen(base, { models: [{ ...card, artefact: { kind: "centroids" } }], current: 1 });
        unseen = 0;
        document.dispatchEvent(new CustomEvent("cl:queue"));  // the summary read a moment ago is read again
        const nothing = await mod.readUnseen(base, { models: [card], current: 1 });
        return { found, none, live, memory, nothing };
        """,
    )
    assert shown == {
        "found": {"model": 1, "count": 5},
        "none": None,
        "live": {"model": 1, "count": 5},
        "memory": None,
        "nothing": None,
    }


@needs_node
def test_the_action_asks_the_current_version_to_suggest_and_says_so():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const action = await mod.suggestAction(base);
        await action.onAction();
        const posted = requests.filter(([method]) => method === "POST");
        return { label: action.actionLabel, posted, toast: document.querySelector("#toasts").textContent };
        """,
    )
    assert shown["label"] == "ui.next.suggest.action"
    assert shown["posted"] == [["POST", "/api/projects/p0001/types/classification/predict"]]
    assert "ui.next.suggest.started" in shown["toast"]
