# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-return.js")


@needs_node
def test_the_place_of_curation_keeps_the_check_the_selection_and_the_image():
    shown = dom_run(
        MODULE,
        """
        const state = (project) => ({ project: { id: project }, check: "odd", task: 2, limits: { min_side: 80 }, ids: ["a", "b"],
          source: "Odd shape", gallery: { group: { kind: "cluster", id: 3 } } });
        const grid = { indexOf: (id) => ({ b: 1 })[id] ?? -1 };
        mod.keepCurationPlace(state("p1"), grid, { id: "b" });
        return mod.takeCurationPlace("p1");
        """,
    )
    assert shown == {
        "projectId": "p1",
        "check": "odd",
        "task": 2,
        "limits": {"min_side": 80},
        "ids": ["a", "b"],
        "source": "Odd shape",
        "gallery": True,
        "group": {"kind": "cluster", "id": 3},
        "imageId": "b",
        "index": 1,
    }
