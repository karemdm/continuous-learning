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
        + """
        await mod.startHealth("p1");
        await mod.readSelection("p1", "detection", ["a", "b"], 2);
        await mod.excludeImages("p1", ["a"], "blurry");
        await mod.restoreImages("p1", ["a"]);
        await mod.restoreImages("p1", null, 4);
        await mod.restoreImages("p1", null);
        await mod.sendToReview("p1", "detection", ["b"]);
        await mod.switchRole("p1", "detection", ["a"], "measure", false);
        return requests.map((r) => [r.method, r.url, r.body]);
        """,
    )
    base = "/api/projects/p1"
    assert shown == [
        ["POST", f"{base}/curation/health", None],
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
