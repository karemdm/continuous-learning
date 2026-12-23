from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_selection_of_curation_keeps_the_order_it_was_made_in():
    # a search by text gives the images best first; the server keeps them in the project's order
    kept = node_json(
        ("components", "curation", "curation-selection.js"),
        "keptInOrder",
        'keptInOrder(["c", "a", "x", "b"], ["a", "b", "c"])',
    )
    assert kept == ["c", "a", "b"]


@needs_node
def test_the_chips_are_read_for_the_images_the_grid_can_show_only_once_health_is_measured():
    shown = dom_run(
        ("components", "curation", "curation-selection.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const data = { flagged: { i0: ["odd"] } };
          return { ok: true, status: 200, headers: new Headers(), json: async () => data };
        };
        const ids = Array.from({ length: 600 }, (_, n) => `i${n}`);
        const s = { project: { id: "p1" }, limits: { dark: 0.1 }, ids, parts: { health: { ready: false } } };
        await mod.refreshFlags(s);
        const before = { asked: asked.length, flagged: s.flagged };
        s.parts.health.ready = true;
        await mod.refreshFlags(s);
        const query = new URL(asked[0], "http://x").searchParams;
        const count = query.get("ids").split(",").length;
        return { before, flagged: s.flagged, count, dark: query.get("dark") };
        """,
    )
    assert shown["before"] == {"asked": 0, "flagged": {}}
    assert shown["flagged"] == {"i0": ["odd"]} and shown["count"] == 500 and shown["dark"] == "0.1"


@needs_node
def test_the_group_chips_are_read_once_the_images_are_embedded():
    shown = dom_run(
        ("components", "curation", "curation-selection.js"),
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const data = { flagged: { a: ["duplicate"] } };
          return { ok: true, status: 200, headers: new Headers(), json: async () => data };
        };
        const parts = { health: { ready: false }, findings: { ready: true } };
        const s = { project: { id: "p1", type: "detection" }, limits: {}, ids: ["a", "b"], parts };
        await mod.refreshFlags(s);
        return { asked, groups: s.groupFlags, flagged: s.flagged };
        """,
    )
    assert shown["asked"] == ["/api/projects/p1/curation/findings/flags?type=detection&ids=a%2Cb"]
    assert shown["groups"] == {"a": ["duplicate"]} and shown["flagged"] == {}
