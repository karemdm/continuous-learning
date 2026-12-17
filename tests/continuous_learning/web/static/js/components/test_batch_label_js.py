# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node


@needs_node
def test_a_batch_label_clears_the_selection_so_the_next_batch_holds_only_what_is_selected_next():
    # an image labelled in one batch must never ride along, unseen, into the next one
    shown = dom_run(
        ("components", "batch-label.js"),
        """
        const region = document.createElement("div");
        region.id = "toasts";
        document.body.append(region);
        const requests = [];
        globalThis.fetch = async (url, init = {}) => {
          const body = init.body ? JSON.parse(init.body) : null;
          requests.push([String(url), body]);
          const data = body ? { updated: body.image_ids, failed: [] } : { per_class: {} };
          return { ok: true, status: 200, json: async () => data, headers: new Headers() };
        };
        let selected = [{ id: "i1", name: "a.png", label: null }, { id: "i2", name: "b.png", label: null }];
        const steps = [];
        const grid = {
          selectedImages: () => selected,
          setLabels: (ids, label) => steps.push(["labels", ids, label.class_id]),
          clearSelection: () => { steps.push(["clear"]); selected = []; },
        };
        const classes = [{ id: "c1", name: "cat", color: "#ff0000" }];
        await mod.startBatchLabel({ project: { id: "p1", type: "classification" }, classes, grid, onLabeled: (ids) => steps.push(["done", ids]) });
        document.querySelector("dialog .picker-option").click();
        await tick();
        return { steps, posted: requests.at(-1), left: grid.selectedImages().length };
        """,
    )
    assert shown["steps"] == [["labels", ["i1", "i2"], "c1"], ["clear"], ["done", ["i1", "i2"]]]
    assert shown["posted"] == [
        "/api/projects/p1/types/classification/labels/bulk",
        {"image_ids": ["i1", "i2"], "class_id": "c1"},
    ]
    assert shown["left"] == 0
