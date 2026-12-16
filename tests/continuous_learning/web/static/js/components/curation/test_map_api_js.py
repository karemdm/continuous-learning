from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "map-api.js")

PAGE = """
const requests = [];
let reply = { ok: true, status: 200, data: {} };
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  return { ok: reply.ok, status: reply.status, json: async () => reply.data, headers: new Headers() };
};
const last = () => requests.at(-1);
"""


@needs_node
def test_reading_the_map_asks_for_the_type_and_adds_the_task_only_when_scoped():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply.data = { ready: true };
        const all = await mod.readMap("p1", "detection", null);
        const one = await mod.readMap("p1", "detection", 4);
        const zero = await mod.readMap("p1", "segmentation", 0);
        return { all, urls: requests.map((r) => r.url) };
        """,
    )
    assert shown["all"] == {"ready": True}
    assert shown["urls"] == [
        "/api/projects/p1/curation/map?type=detection",
        "/api/projects/p1/curation/map?type=detection&task=4",
        "/api/projects/p1/curation/map?type=segmentation&task=0",
    ]


@needs_node
def test_starting_the_map_and_choosing_a_clustering_send_the_job_requests():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply.data = { id: "j1" };
        const job = await mod.startMap("p1");
        const start = { ...last() };
        await mod.setClustering("p1", { method: "kmeans", k: 5 });
        return { job, start, clustering: last() };
        """,
    )
    assert shown["job"] == {"id": "j1"}
    assert shown["start"] == {
        "url": "/api/projects/p1/curation/map",
        "method": "POST",
        "body": None,
    }
    assert shown["clustering"] == {
        "url": "/api/projects/p1/curation/clustering",
        "method": "PUT",
        "body": {"method": "kmeans", "k": 5},
    }


@needs_node
def test_installing_the_better_layout_sends_the_consent_the_dialog_collected():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.installUmap();
        return last();
        """,
    )
    assert shown == {
        "url": "/api/ml/install-extra",
        "method": "POST",
        "body": {"extra": "umap", "consent": True},
    }


@needs_node
def test_region_calls_use_the_region_address_with_the_right_verbs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.readRegions("p1");
        await mod.saveRegion("p1", { ids: ["a"], name: "R" });
        await mod.changeRegion("p1", "r9", { color: "#00ff00" });
        await mod.deleteRegion("p1", "r9");
        await mod.restoreRegion("p1", { id: "r9", name: "R" });
        return requests;
        """,
    )
    base = "/api/projects/p1/curation/regions"
    assert [(r["method"], r["url"]) for r in shown] == [
        ("GET", base),
        ("POST", base),
        ("PATCH", f"{base}/r9"),
        ("DELETE", f"{base}/r9"),
        ("POST", f"{base}/restore"),
    ]
    assert shown[1]["body"] == {"ids": ["a"], "name": "R"}
    assert shown[2]["body"] == {"color": "#00ff00"}
    assert shown[4]["body"] == {"id": "r9", "name": "R"}


@needs_node
def test_tag_names_are_read_as_a_plain_list_and_adding_a_tag_posts_the_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        reply.data = { tags: [{ name: "cats" }, { name: "dogs" }] };
        const names = await mod.readTagNames("p1");
        reply.data = { ids: ["a", "b"] };
        const added = await mod.addTag("p1", ["a", "b"], "cats");
        return { names, added, last: last() };
        """,
    )
    assert shown["names"] == ["cats", "dogs"]
    assert shown["added"] == {"ids": ["a", "b"]}
    assert shown["last"] == {
        "url": "/api/projects/p1/tags/add",
        "method": "POST",
        "body": {"ids": ["a", "b"], "tag": "cats"},
    }


@needs_node
def test_a_refusal_is_thrown_without_a_toast_because_the_calls_are_quiet():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const toasts = document.createElement("div");
        toasts.id = "toasts";
        document.body.append(toasts);
        reply = { ok: false, status: 409, data: { code: "job_running", params: {}, detail: "Busy" } };
        let caught = null;
        try {
          await mod.startMap("p1");
        } catch (error) {
          caught = { status: error.status, code: error.code };
        }
        return { caught, toasts: toasts.children.length };
        """,
    )
    assert shown == {"caught": {"status": 409, "code": "job_running"}, "toasts": 0}
