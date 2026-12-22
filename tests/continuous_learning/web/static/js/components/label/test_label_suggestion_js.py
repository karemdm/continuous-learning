from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_an_answer_without_a_suggestion_is_not_kept_so_a_later_one_shows():
    expression = """await (async () => {
        const answers = [{ has_suggestion: false }, { has_suggestion: true, level: "uncertain" }];
        const answer = { ok: true, status: 200, headers: new Headers() };
        globalThis.fetch = async () => ({ ...answer, json: async () => answers.shift() });
        const reader = createSuggestions({ projectId: "p0001", type: "anomaly" });
        const first = await reader.load("i1");
        const second = await reader.load("i1");
        const kept = await reader.load("i1");
        return [first.has_suggestion, second.has_suggestion, kept === second];
    })()"""
    assert node_json(("components", "label", "label-suggestion.js"), "createSuggestions", expression) == [
        False,
        True,
        True,
    ]
