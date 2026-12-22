# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-return.js")


@needs_node
def test_the_place_of_curation_is_kept_once_for_its_project_and_forgotten_when_taken():
    shown = dom_run(
        MODULE,
        """
        const state = (project) => ({ project: { id: project }, check: "odd", task: 2, limits: { min_side: 80 }, ids: ["a", "b"],
          source: "Odd shape", gallery: { group: { kind: "cluster", id: 3 } } });
        const grid = { indexOf: (id) => ({ b: 1 })[id] ?? -1 };
        mod.keepCurationPlace(state("p1"), grid, { id: "b" });
        const other = mod.takeCurationPlace("p2");  // another project's tab does not get it, and it is forgotten
        mod.keepCurationPlace(state("p1"), grid, { id: "b" });
        const place = mod.takeCurationPlace("p1");
        return { other, place, again: mod.takeCurationPlace("p1") };
        """,
    )
    assert shown["other"] is None and shown["again"] is None
    assert shown["place"] == {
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
