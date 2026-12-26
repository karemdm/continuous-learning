# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node
from tests.continuous_learning.web.project_dialogs_stub import PROJECT_DIALOGS_STUB

MODULE = ("components", "project-delete.js")


@needs_node
def test_deleting_a_project_asks_for_the_name_only_to_delete_it_for_good():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        const deleted = [];
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, (project) => deleted.push(project.id));
        const dialog = document.querySelector("dialog");
        const button = dialog.querySelector(".btn-danger");
        const input = dialog.querySelector("#delete-project-name");
        const purge = dialog.querySelector("#delete-project-purge");
        const images = () => dialog.querySelector('[data-impact="images"]').textContent;
        const out = { impact: [...dialog.querySelectorAll("[data-impact]")].map((li) => li.dataset.impact), first: [button.disabled, input.closest("[hidden]") !== null],
          label: dialog.querySelector('label[for="delete-project-name"]').textContent, toTrash: images() };
        purge.checked = true;
        purge.dispatchEvent(new Event("change"));
        out.asked = [button.disabled, input.closest("[hidden]") !== null];
        out.forGood = images();
        type(input, "Dogs");
        out.wrong = button.disabled;
        type(input, " Cats ");
        out.right = button.disabled;
        purge.checked = false;
        purge.dispatchEvent(new Event("change"));
        enter(input);
        await tick();
        await tick();
        out.sent = requests.at(-1);
        out.deleted = deleted;
        return out;
        """,
    )
    assert shown["impact"] == ["images", "labels"]
    # the trash keeps the files, thumbnails and embeddings: the images line says they go only for good
    assert shown["toTrash"] == "ui.delete.impact.images_to_trash"
    assert shown["forGood"] == "ui.delete.impact.images"
    assert shown["first"][0] is False and shown["first"][1] is True
    assert shown["asked"] == [True, False] and shown["wrong"] is True and shown["right"] is False
    assert shown["label"] == "ui.project.delete_type"
    assert shown["sent"] == ["DELETE", "/api/projects/p1", None] and shown["deleted"] == ["p1"]


@needs_node
def test_the_toast_after_a_delete_offers_undo_that_restores_the_project_from_the_trash():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        answers["/api/trash"] = { projects: [{ id: "c9", project_id: "p1", name: "Cats" }, { id: "c1", project_id: "p1", name: "Cats" }] };
        const order = [];
        const restored = [];
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, async () => { order.push("page"); }, (project) => restored.push(project.id));
        document.querySelector("dialog .btn-danger").click();
        for (let i = 0; i < 8; i += 1) await tick();
        const buttons = toasts.querySelectorAll("button").map((button) => button.textContent);
        toasts.querySelectorAll("button").find((button) => button.textContent === "ui.project.deleted_undo").click();
        for (let i = 0; i < 8; i += 1) await tick();
        return { order, buttons, calls: requests.slice(-2), restored };
        """,
    )
    assert shown["order"] == ["page"] and "ui.project.deleted_undo" in shown["buttons"]
    assert shown["calls"] == [
        ["GET", "/api/trash", None],
        ["POST", "/api/trash/c9/restore", {}],
    ]  # the last deleted copy
    assert shown["restored"] == ["p1"]


@needs_node
def test_undo_with_the_name_taken_meanwhile_asks_for_another_name_and_restores_it():
    shown = dom_run(
        MODULE,
        PROJECT_DIALOGS_STUB
        + """
        answers["/api/trash"] = { projects: [{ id: "c9", project_id: "p1", name: "Cats" }] };
        const restored = [];
        const answer = globalThis.fetch;
        globalThis.fetch = async (url, init = {}) =>
          init.method === "POST" && String(url).endsWith("/restore") && !init.body.includes("name")
            ? { ok: false, status: 409, json: async () => ({ code: "name_taken", params: { name: "Cats" } }), headers: new Headers() }
            : answer(url, init);
        await mod.deleteProjectDialog({ id: "p1", name: "Cats" }, async () => {}, (project) => restored.push(project.id));
        document.querySelector("dialog .btn-danger").click();
        for (let i = 0; i < 8; i += 1) await tick();
        toasts.querySelectorAll("button").find((button) => button.textContent === "ui.project.deleted_undo").click();
        for (let i = 0; i < 8; i += 1) await tick();
        const field = document.querySelector("#tr-name");
        const asked = field !== null && field.value !== "";
        document.querySelector("dialog .btn-primary").click();
        for (let i = 0; i < 8; i += 1) await tick();
        await new Promise((resolve) => setTimeout(resolve, 5));
        return { asked, last: requests.at(-1)[0] + " " + requests.at(-1)[1], named: requests.at(-1)[2]?.name !== undefined, restored };
        """,
    )
    assert shown["asked"] is True and shown["named"] is True
    assert shown["last"] == "POST /api/trash/c9/restore" and shown["restored"] == ["p1"]
