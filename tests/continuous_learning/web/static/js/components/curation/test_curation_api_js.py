# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-api.js")

PAGE = """
const requests = [];
let broken = [];
const answer = (ok, status, data) => ({ ok, status, json: async () => data, headers: new Headers() });
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  requests.push({ url: path, method: init.method ?? "GET",
    body: init.body ? JSON.parse(init.body) : null });
  if (broken.some((part) => path.includes(part))) {
    return answer(false, 500, { code: "boom" });
  }
  return answer(true, 200, { path });
};
"""


@needs_node
def test_reading_curation_asks_every_part_with_the_type_and_the_limits():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const parts = await mod.readCuration("p1", "detection", { min_side: 64, dark: 0.08 });
        const urls = requests.map((r) => r.url).sort();
        await mod.readHealth("p1", { dark: 0.1 }, 3);
        const scoped = requests.at(-1).url;
        await mod.readHealth("p1", { dark: 0.1 }, null, "blurry", 100);
        const page = requests.at(-1).url;
        await mod.readHealthFlags("p1", { dark: 0.1 }, ["a", "b"]);
        const flags = requests.at(-1).url;
        return { urls, keys: Object.keys(parts), health: parts.health.path, scoped, page, flags };
        """,
    )
    assert shown["scoped"] == "/api/projects/p1/curation/health?dark=0.1&task=3"  # the server reads the scope
    assert shown["page"] == "/api/projects/p1/curation/health?dark=0.1&tile=blurry&offset=100"
    assert (
        shown["flags"] == "/api/projects/p1/curation/health/flags?dark=0.1&ids=a%2Cb"
    )  # the images shown only
    assert shown["urls"] == [
        "/api/projects/p1/curation/findings?type=detection",
        "/api/projects/p1/curation/health?min_side=64&dark=0.08",
        "/api/projects/p1/curation/label-check?type=detection",
    ]
    assert shown["keys"] == ["findings", "labelCheck", "health"]


@needs_node
def test_the_excluded_images_are_read_a_page_at_a_time_in_the_scope_by_the_server():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.readExcludedPage("p1", "detection", null, 0, 50);
        await mod.readExcludedPage("p1", "detection", 3, 100, 50);
        broken = ["image_state"];
        const failed = await mod.readExcludedPage("p1", "detection", null, 0, 50);
        return { urls: requests.map((r) => r.url), failed };
        """,
    )
    base = "/api/projects/p1/images?image_state=excluded&type=detection"
    assert shown["urls"][:2] == [f"{base}&offset=0&limit=50", f"{base}&offset=100&limit=50&task=3"]
    assert shown["failed"] is None


@needs_node
def test_a_part_that_fails_is_null_and_the_others_still_arrive():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        broken = ["label-check"];
        const parts = await mod.readCuration("p1", "segmentation", {});
        return { labelCheck: parts.labelCheck, findings: parts.findings !== null,
                 health: parts.health !== null, toast: document.querySelectorAll(".toast").length };
        """,
    )
    assert shown == {"labelCheck": None, "findings": True, "health": True, "toast": 0}


@needs_node
def test_picks_add_the_task_scope_only_when_there_is_one():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.readPicks("p1", "detection", 20, null);
        await mod.readPicks("p1", "detection", 5, 3);
        return requests.map((r) => r.url);
        """,
    )
    assert shown == [
        "/api/projects/p1/curation/picks?type=detection&count=20",
        "/api/projects/p1/curation/picks?type=detection&count=5&task=3",
    ]


@needs_node
def test_the_actions_post_their_ids_to_the_right_paths():
    shown = dom_run(
        MODULE,
        PAGE
        + PIECES
        + """
        await mod.startHealth("p1");
        await mod.startHealth("p1", true);
        await mod.readSelectionSummary("p1", "detection", ["a", "b"], 2);
        await mod.excludeImages("p1", ["a"], "blurry");
        await mod.restoreImages("p1", ["a"]);
        await mod.restoreImages("p1", null, 4);
        await mod.restoreImages("p1", null);
        await mod.sendToReview("p1", "detection", ["b"]);
        await mod.switchRole("p1", "detection", ["a"], "measure", false);
        await mod.trashImages("p1", ["c"]);
        await mod.trashImages("p1", ["c"], true);
        return requests.map((r) => [r.method, r.url, r.body]);
        """,
    )
    base = "/api/projects/p1"
    assert shown == [
        ["POST", f"{base}/curation/health", None],
        ["POST", f"{base}/curation/health?by_app=true", None],
        [
            "POST",
            f"{base}/curation/selection",
            {"ids": ["a", "b"], "type": "detection", "task": 2, "limit": 1},
        ],
        ["POST", f"{base}/images/exclude", {"ids": ["a"], "reason": "blurry"}],
        ["POST", f"{base}/images/restore", {"ids": ["a"]}],
        ["POST", f"{base}/images/restore", {"task": 4}],  # every excluded image of the task
        ["POST", f"{base}/images/restore", {}],  # every excluded image
        ["POST", f"{base}/curation/review", {"ids": ["b"], "type": "detection"}],
        [
            "POST",
            f"{base}/curation/role",
            {"ids": ["a"], "type": "detection", "role": "measure", "confirm": False},
        ],
        ["POST", f"{base}/images/trash", {"ids": ["c"]}],
        ["POST", f"{base}/images/trash/restore", {"ids": ["c"]}],  # the undo
    ]


@needs_node
def test_an_action_that_the_server_refuses_throws_without_a_toast():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        broken = ["/images/exclude"];
        let code = null;
        try { await mod.excludeImages("p1", ["a"], "other"); } catch (error) { code = error.code; }
        return { code, toasts: document.querySelectorAll(".toast").length };
        """,
    )
    assert shown == {"code": "boom", "toasts": 0}


@needs_node
def test_the_number_of_picks_asked_for_is_kept_per_project_and_type():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const before = mod.savedPickCount("p1", "classification");
        mod.savePickCount("p1", "classification", 30);
        return { before, after: mod.savedPickCount("p1", "classification"),
                 other: mod.savedPickCount("p1", "detection") };
        """,
    )
    assert shown == {"before": None, "after": 30, "other": None}


PIECES = """
const sent = [];
globalThis.fetch = async (url, init = {}) => {
  const sentBody = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body: sentBody });
  const body = { ids: [], ...sentBody };
  const path = String(url).split("/").slice(4).join("/");
  sent.push([path, body.ids.length, body.confirm]);
  const first = body.ids[0];
  const answers = {
    "curation/selection": { ids: body.ids, summary: { count: body.ids.length, taught: 1, measure: 0, in_progress: 0, unlabeled: 0,
      suggested: 2, classes: ["c1", first === "i0" ? "c2" : "c1"], tasks: { 1: body.ids.length } } },
    "images/exclude": { ids: body.ids.slice(0, 1) },
    "images/restore": { ids: body.ids.slice(0, 1) },
    "curation/review": { queued: sent.length, skipped: [first] },
    "curation/role": { applied: body.confirm, role: body.role, changes: 3, versions: [1, 2], leaving_measure: 1,
      ...(body.confirm ? { failed: [{ id: first, reason: "gone" }] } : {}) },
  };
  return { ok: true, status: 200, json: async () => answers[path] ?? {}, headers: new Headers() };
};
const ids = Array.from({ length: 10_001 }, (_, at) => `i${at}`);
"""


@needs_node
def test_a_list_of_images_goes_in_pieces_and_comes_back_as_one_answer():
    shown = dom_run(
        MODULE,
        PAGE
        + PIECES
        + """
        const selection = await mod.readSelectionSummary("p1", "classification", ids, null);
        return {
          selection: { ...selection, ids: selection.ids.length },
          excluded: await mod.excludeImages("p1", ids, "other"),
          restored: await mod.restoreImages("p1", ids),
          review: await mod.sendToReview("p1", "classification", ids),
          asked: await mod.switchRole("p1", "classification", ids, "measure", false),
          made: await mod.switchRole("p1", "classification", ids, "measure", true),
          sent,
        };
        """,
    )
    assert shown["selection"] == {
        "summary": {
            "count": 10_001,
            "taught": 2,
            "measure": 0,
            "in_progress": 0,
            "unlabeled": 0,
            "suggested": 4,
            "classes": ["c1", "c2"],
            "tasks": {"1": 10_001},
        },
        "ids": 10_001,
    }
    assert shown["excluded"] == {"ids": ["i0", "i10000"]} and shown["restored"] == {"ids": ["i0", "i10000"]}
    assert shown["review"] == {
        "queued": 8,
        "skipped": ["i0", "i10000"],
    }  # the size of the queue after the last
    assert shown["asked"] == {
        "applied": False,
        "role": "measure",
        "changes": 6,
        "versions": [1, 2],
        "leaving_measure": 2,
    }
    made = shown["made"]  # the change itself goes in pieces of 500, so its dialog can say how far it is
    assert made["changes"] == 63 and len(made["failed"]) == 21
    assert made["failed"][0] == {"id": "i0", "reason": "gone"} and made["failed"][-1]["id"] == "i10000"
    assert {size for _, size, _ in shown["sent"]} == {10_000, 500, 1}  # never more than the API takes at once
