# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

SETUP = """
const asked = [];
let refuse = true;
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push([init.method ?? "GET", path, init.body ?? null]);
  const answer = (status, body) => ({ ok: status < 400, status, headers: new Headers(), json: async () => body });
  if (path === "/api/projects") return answer(200, { projects: [{ name: "Parts" }, { name: "Parts (2)" }] });
  if (refuse && path.endsWith("/restore") && !JSON.parse(init.body ?? "{}").name) return answer(409, { code: "name_taken", params: { name: "Parts" } });
  return answer(200, { id: "p1", name: JSON.parse(init.body).name ?? "Parts" });
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const item = { id: "p1-2026", name: "Parts" };
let reloaded = 0;
const reload = () => { reloaded += 1; };
const settle = async () => { for (let i = 0; i < 8; i += 1) await tick(); };
"""


@needs_node
def test_a_taken_name_asks_for_another_one_that_starts_free_and_restores_under_it():
    shown = dom_run(
        ("components", "trash-restore.js"),
        SETUP
        + """
        await mod.restoreFromTrash(item, reload);
        const field = document.querySelector("#tr-name");
        const proposal = field.value;
        const during = reloaded;
        document.querySelector("dialog .dialog-foot .btn-primary").click();
        await settle();
        return { proposal, during, reloaded, sent: asked.filter(([method]) => method === "POST").map(([, path, body]) => [path, body]) };
        """,
    )
    assert shown["proposal"] == "Parts (3)"  # (2) is taken too
    assert shown["during"] == 0  # the list is read again only after the project is back
    assert shown["reloaded"] == 1
    assert shown["sent"] == [
        ["/api/trash/p1-2026/restore", "{}"],
        ["/api/trash/p1-2026/restore", '{"name":"Parts (3)"}'],
    ]


@needs_node
def test_a_free_name_restores_at_once_and_a_name_in_use_keeps_the_dialog_open():
    shown = dom_run(
        ("components", "trash-restore.js"),
        SETUP
        + """
        refuse = false;
        await mod.restoreFromTrash(item, reload);
        const direct = [reloaded, document.querySelector("#tr-name") === null];
        refuse = true;
        await mod.restoreFromTrash(item, reload);
        const field = document.querySelector("#tr-name");
        field.value = "parts (2)";
        field.dispatchEvent(new Event("input"));
        document.querySelector("dialog .dialog-foot .btn-primary").click();
        await settle();
        return [direct, document.querySelector("#tr-name") !== null, asked.filter(([, , body]) => body && body.includes("parts (2)")).length];
        """,
    )
    assert shown == [[1, True], True, 0]  # a name in use is not sent


@needs_node
def test_a_restored_project_comes_with_a_link_to_open_it():
    shown = dom_run(
        ("components", "trash-restore.js"),
        SETUP
        + """
        refuse = false;
        await mod.restoreFromTrash(item, reload);
        const action = document.querySelector("#toasts .toast button.toast-action, #toasts .toast button");
        return { label: action?.textContent };
        """,
    )
    assert shown == {"label": "ui.project.menu.open"}
