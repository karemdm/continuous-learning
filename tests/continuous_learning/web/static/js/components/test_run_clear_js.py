# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "run-clear.js")


@needs_node
def test_the_runs_of_deleted_versions_are_removed_only_after_the_confirmation():
    shown = dom_run(
        MODULE,
        """
        const requests = [];
        globalThis.fetch = async (url, init = {}) => {
          requests.push([init.method ?? "GET", String(url)]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ removed: 1 }) };
        };
        const runs = [{ model: 2, model_exists: false }, { model: 1, model_exists: true }, { model: null }];
        let done = 0;
        const none = mod.clearDeletedButton("/api/projects/p1/types/classification", runs.slice(1), () => {});
        const button = mod.clearDeletedButton("/api/projects/p1/types/classification", runs, () => { done += 1; });
        button.click();
        const dialog = document.querySelector("dialog");
        const asked = [requests.length, dialog.querySelector(".dialog-foot .btn-danger").textContent];
        dialog.querySelector(".dialog-foot .btn-danger").click();
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { none, text: button.textContent, gone: runs.map(mod.versionGone), asked, requests, done };
        """,
    )
    assert shown["none"] is None and shown["text"] == "ui.models.runs.clear_deleted"
    assert shown["gone"] == [True, False, False]
    assert shown["asked"] == [0, "ui.models.runs.clear_deleted_confirm"]
    assert shown["requests"] == [["DELETE", "/api/projects/p1/types/classification/runs/deleted"]]
    assert shown["done"] == 1
    for language in ("en", "pt"):
        assert "{count}" in texts(language)["ui.models.runs.clear_deleted_what.one"]
