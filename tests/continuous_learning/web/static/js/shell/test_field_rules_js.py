from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_name_and_description_rules_are_the_servers_rules():
    names = "nameProblem, descriptionProblem, isBlankPath"
    expression = (
        '[nameProblem(" \t "), nameProblem("a".repeat(80)), nameProblem("ç".repeat(81)),'
        ' descriptionProblem("x".repeat(500)), descriptionProblem("x".repeat(501)),'
        ' isBlankPath("  "), isBlankPath(" /tmp ")]'
    )
    empty, longest, too_long, description_ok, description_long, blank, typed = node_json(
        ("shell", "field-rules.js"), names, expression
    )
    assert empty == {"code": "name_empty", "params": {}}
    assert longest is None
    assert too_long == {"code": "name_too_long", "params": {"length": 81, "max": 80}}
    assert description_ok is None
    assert description_long == {"code": "name_too_long", "params": {"length": 501, "max": 500}}
    assert blank is True and typed is False
