from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("components", "curation", "curation-state.js")

HEALTH = """
const health = { ready: true, findings: {
  tiny: [{ id: "a", task: 1 }, { id: "b", task: 2 }],
  odd_shape: [{ id: "a", task: 1 }, { id: "c", task: null }],
  dark: [{ id: "d", task: 1 }],
} };
"""


@needs_node
def test_a_new_state_starts_on_leaks_with_default_limits_that_are_not_shared():
    shown = node_run(
        MODULE,
        """
        const project = { id: "p1", type: "detection" };
        const a = mod.createState({ project, classes: [], getTasks: () => [], getTotal: () => 3,
          signal: null });
        const b = mod.createState({ project, classes: [], getTasks: () => [], getTotal: () => 3,
          signal: null });
        a.limits.min_side = 999;
        return { check: a.check, task: a.task, ids: a.ids, project: a.project.id, total: a.getTotal(),
                 own: b.limits.min_side, defaults: mod.DEFAULT_LIMITS.min_side, parts: a.parts,
                 excluded: [a.excludedView.offset, a.excludedView.chosen.size, a.excludedView.every] };
        """,
    )
    assert shown["check"] == "leaks"
    assert shown["task"] is None
    assert shown["ids"] == []
    assert shown["total"] == 3
    assert shown["own"] == shown["defaults"] == 64
    assert shown["parts"] == {"findings": None, "labelCheck": None, "health": None, "excluded": None}
    assert shown["excluded"] == [0, 0, False]  # the first page of the excluded images, nothing ticked


@needs_node
def test_scope_keeps_every_row_without_a_task_and_only_the_matching_ones_with_one():
    shown = node_run(
        MODULE,
        """
        const groups = [{ images: [{ task: 1 }, { task: 2 }] }, { images: [{ task: 2 }] }, { images: [] }];
        return { all: mod.inScope({ task: 5 }, null), match: mod.inScope({ task: 5 }, 5),
                 other: mod.inScope({ task: 4 }, 5), nothing: mod.inScope({ task: null }, 5),
                 groupsAll: mod.groupsInScope(groups, null).length,
                 groupsOne: mod.groupsInScope(groups, 1).length,
                 groupsTwo: mod.groupsInScope(groups, 2).length };
        """,
    )
    assert shown["all"] is True
    assert shown["match"] is True
    assert shown["other"] is False
    assert shown["nothing"] is False
    assert (shown["groupsAll"], shown["groupsOne"], shown["groupsTwo"]) == (2, 1, 2)


@needs_node
def test_health_rows_list_each_image_once_under_the_first_issue_that_found_it():
    shown = node_run(
        MODULE,
        HEALTH
        + """
        const rows = mod.healthRows(health, ["tiny", "odd_shape"], null);
        const scoped = mod.healthRows(health, ["tiny", "odd_shape"], 2);
        return { rows: rows.map((r) => [r.id, r.issue]), scoped: scoped.map((r) => r.id),
                 empty: mod.healthRows(null, ["tiny"], null), unknown: mod.healthRows(health,
                   ["blurry"], null) };
        """,
    )
    assert shown["rows"] == [["a", "tiny"], ["b", "tiny"], ["c", "odd_shape"]]
    assert shown["scoped"] == ["b"]
    assert shown["empty"] == []
    assert shown["unknown"] == []


@needs_node
def test_counts_are_null_for_parts_that_are_missing_or_not_ready():
    shown = node_run(
        MODULE,
        """
        const s = { parts: { findings: null, labelCheck: null, health: null, excluded: null },
          task: null, picks: null };
        const counts = mod.countChecks(s);
        return Object.fromEntries(mod.CHECKS.map((c) => [c, counts[c]]));
        """,
    )
    assert set(shown) == set(
        [
            "leaks",
            "duplicates",
            "similar",
            "mislabels",
            "unusable",
            "odd",
            "exposure",
            "blurry",
            "picks",
            "excluded",
        ]
    )
    assert all(value is None for value in shown.values())


@needs_node
def test_counts_follow_the_scope_and_wait_for_the_similar_check():
    shown = node_run(
        MODULE,
        HEALTH
        + """
        const group = (task) => ({ images: [{ task }] });
        const parts = {
          findings: { ready: true, similar_ready: false, leaks: [group(1)], duplicates: [group(1),
            group(2)], similar: [group(1)] },
          labelCheck: { ready: true, suspects: [{ task: 1 }, { task: 2 }, { task: 2 }] },
          health: { ...health, tiles: { unusable: 0, odd: 3, exposure: 1, blurry: 0 } },  // by the server
          excluded: { total: 1, items: [{ task: 2 }] },  // the server reads the scope
        };
        const all = mod.countChecks({ parts, task: null, picks: { picks: [{}, {}] } });
        const scoped = { ...parts, health: { ...health, tiles: { odd: 1 } } };  // read again for the task
        const one = mod.countChecks({ parts: scoped, task: 2, picks: null });
        return { all, one };
        """,
    )
    assert shown["all"]["leaks"] == 1
    assert shown["all"]["duplicates"] == 2
    assert shown["all"]["similar"] is None
    assert shown["all"]["mislabels"] == 3
    assert shown["all"]["picks"] == 2
    assert shown["all"]["odd"] == 3
    assert shown["all"]["exposure"] == 1
    assert shown["one"]["duplicates"] == 1
    assert shown["one"]["mislabels"] == 2
    assert shown["one"]["odd"] == 1 and shown["one"]["exposure"] == 0
    assert shown["one"]["picks"] is None
    assert shown["one"]["excluded"] == 1
