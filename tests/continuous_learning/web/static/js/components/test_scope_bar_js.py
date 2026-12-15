from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_scope_of_the_grid_is_a_task_and_a_job_and_never_a_job_alone():
    expression = (
        "[scopeQuery(WHOLE), scopeQuery({task: 2, job: null}), scopeQuery({task: 2, job: 3}),"
        " scopeQuery({task: null, job: 3})]"
    )
    result = node_json(("components", "scope-bar.js"), "scopeQuery, WHOLE", expression)
    assert result == [{}, {"task": "2"}, {"task": "2", "job": "3"}, {}]
