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
    assert description_long == {"code": "text_too_long", "params": {"length": 501, "max": 500}}
    assert blank is True and typed is False


@needs_node
def test_a_new_name_is_refused_when_another_project_has_it_ignoring_case():
    expression = (
        '(() => { const rule = freeNameRule(new Set([nameKey("Ação")]));'
        ' return [rule("  AÇÃO "), rule("Other"), rule(" ")]; })()'
    )
    taken, free, empty = node_json(("shell", "field-rules.js"), "freeNameRule, nameKey", expression)
    assert taken == {"code": "name_taken", "params": {"name": "AÇÃO"}}
    assert free is None
    assert empty["code"] == "name_empty"


@needs_node
def test_a_proposed_name_is_the_next_free_number_and_fits_the_limit():
    expression = (
        '(() => { const taken = new Set([nameKey("Parts"), nameKey("parts (2)")]);'
        ' return [suggestName("Parts", taken), suggestName("Other", taken),'
        ' suggestName("x".repeat(80), new Set())]; })()'
    )
    numbered, other, long = node_json(("shell", "field-rules.js"), "suggestName, nameKey", expression)
    assert numbered == "Parts (3)"
    assert other == "Other (2)"
    assert len(long) == 80 and long.endswith(" (2)")
