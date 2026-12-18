from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "label", "label-helpers.js")


@needs_node
def test_the_accept_key_never_starts_a_class_search_even_before_the_suggestion_is_there():
    expression = (
        '[isAcceptKey({code: "KeyA", key: "a", shiftKey: false}),'
        ' isAcceptKey({code: "KeyA", key: "A", shiftKey: true}),'
        ' isAcceptKey({code: "KeyS", key: "s", shiftKey: false})]'
    )
    assert node_json(MODULE, "isAcceptKey", expression) == [True, False, False]


@needs_node
def test_only_a_single_letter_key_starts_the_class_search():
    expression = '["a", "É", "1", "Enter", "+", " "].map((key) => isLetter({ key }))'
    assert node_json(MODULE, "isLetter", expression) == [True, True, False, False, False, False]


@needs_node
def test_the_scope_is_read_and_a_job_that_does_not_exist_is_refused():
    found = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(url);
          const body = url.includes("/jobs") ? { jobs: [{ n: 1, state: "done" }, { n: 2 }] } : { id: 7 };
          return { status: 200, ok: true, headers: { get: () => null }, json: async () => body };
        };
        const ok = await mod.readScope("p", "detection", { task: 7, job: 2 });
        const whole = await mod.readScope("p", "detection", { task: 7, job: null });
        const refused = await mod.readScope("p", "detection", { task: 7, job: 9 }).catch((e) => e.code);
        return { ok, whole, refused, first: asked[0] };
        """,
    )
    assert found["ok"] == {"task": {"id": 7}, "jobs": [1, 2], "states": {"1": "done", "2": "new"}}
    assert found["whole"]["jobs"] == [1, 2]
    assert found["refused"] == "task_job_not_found"
    assert found["first"] == "/api/projects/p/tasks/7?type=detection"
