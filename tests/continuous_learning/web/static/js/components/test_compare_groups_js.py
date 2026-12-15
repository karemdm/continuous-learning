from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static

from continuous_learning.core.errors import texts


@needs_node
def test_compare_by_group_notes_the_change_of_each_group_and_follows_the_pair():
    names = "changeNote, compareGroupsErrorText"
    expression = (
        "[changeNote({status: 'measured', change: 'better'}, 'macro_f1'),"
        " changeNote({status: 'measured', change: 'worse'}, 'map50'),"
        " changeNote({status: 'measured', change: 'no_clear_difference'}, 'auroc'),"
        " changeNote({status: 'not_enough_data', change: null}, 'auroc'),"
        " changeNote({status: 'none', change: null}, 'map50'),"
        " compareGroupsErrorText({code: 'groups_not_available', params: {reason: 'answers_not_kept'}}),"
        " compareGroupsErrorText({code: 'groups_not_available', params: {reason: 'output'}})]"
    )
    better, worse, same, short, nothing, answers, regions = node_json(
        ("components", "compare-groups.js"), names, expression
    )
    assert better == {"key": "ui.models.compare.groups.better", "tone": "group-better"}
    assert worse["tone"] == "group-worse" and same["key"] == "ui.models.compare.groups.same"
    assert short == {"key": "ui.evaluate.groups.short_side", "tone": "short-cell"}
    assert nothing["key"] == "ui.evaluate.groups.nothing"
    assert answers.endswith("compare.groups.unavailable_answers") and regions.endswith("unavailable.output")
    panel = read_static("js", "components", "compare-panel.js")
    assert (
        "hideCompareGroups(s.groups);" in panel and "showCompareGroups(s.groups, s.a, s.b, s.asked);" in panel
    )
    for language in ("en", "pt"):
        words = texts(language)
        assert "{version}" in words["ui.models.compare.groups.better"]
        assert "{version}" in words["ui.models.compare.groups.worse"]
