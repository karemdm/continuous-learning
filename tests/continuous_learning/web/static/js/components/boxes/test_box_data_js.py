from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

SETUP = """
const quiet = () => new Proxy(function () {}, {
  get: (target, key) => (key === Symbol.toPrimitive ? () => 0 : key === "then" ? undefined : quiet()),
  apply: () => quiet(),
});
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(String(url));
  return { ok: true, status: 200, json: async () => ({ per_class: {}, suggestions: {}, status: null }),
    headers: new Headers() };
};
const make = () => new Proxy({
  base: "/api/projects/p1/boxes",
  scope: null,
  classIds: [],
  includeHeld: false,
  project: { id: "p1", type: "detection" },
  session: { pending: () => false },
  check: false,
  counts: null,
  endNote: false,
}, { get: (target, key) => (key in target ? target[key] : quiet()), set: (t, k, v) => (t[k] = v, true) });
"""


@needs_node
def test_the_summary_after_an_edit_reads_the_progress_and_the_review_again():
    asked = dom_run(
        ("components", "boxes", "box-data.js"),
        SETUP
        + """
        await mod.refreshSummary(make());
        return asked;
        """,
    )
    assert asked == [
        "/api/projects/p1/boxes/labels/summary",
        "/api/projects/p1/boxes/labels/summary?",
        "/api/projects/p1/boxes/suggestions/summary?",
    ]


@needs_node
def test_the_summary_after_an_edit_of_the_label_screen_reads_both_again():
    asked = dom_run(
        ("components", "label", "label-review.js"),
        SETUP
        + """
        await mod.refreshSummary(make());
        return asked;
        """,
    )
    assert len(asked) >= 2, asked
