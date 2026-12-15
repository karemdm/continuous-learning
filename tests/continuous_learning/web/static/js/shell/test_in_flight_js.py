from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_a_second_press_while_an_action_runs_is_ignored():
    expression = (
        "await (async () => { let n = 0; const key = {};"
        " const slow = () => new Promise((done) => setTimeout(() => done(++n), 20));"
        " const [a, b] = await Promise.all([guarded(key, slow), guarded(key, slow)]);"
        " const c = await guarded(key, slow); return [a, b === SKIPPED, c, n, busy(key)]; })()"
    )
    found = node_json(("shell", "in-flight.js"), "busy, guarded, SKIPPED", expression)
    assert found == [1, True, 2, 2, False]
