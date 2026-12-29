from tests.continuous_learning.web.page_helpers import needs_node, node_run

MODULE = ("components", "curation", "curation-state.js")

HEALTH = """
const health = { ready: true, counts: { tiny: 2, odd_shape: 2, dark: 1 } };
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
                 own: b.limits.min_side, parts: a.parts,
                 excluded: [a.excludedView.offset, a.excludedView.chosen.size, a.excludedView.every] };
        """,
    )
    assert shown["check"] == "leaks"
    assert shown["task"] is None
    assert shown["ids"] == []
    assert shown["total"] == 3
    assert shown["own"] == 64
    assert shown["parts"] == {"findings": None, "labelCheck": None, "health": None, "excluded": None}
    assert shown["excluded"] == [0, 0, False]  # the first page of the excluded images, nothing ticked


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
        const parts = {
          findings: { ready: true, similar_ready: false, counts: { leaks: 1, duplicates: 2, similar: 1 } },
          labelCheck: { ready: true, count: 3 },  // counted by the server in the scope
          health: { ...health, tiles: { unusable: 0, odd: 3, exposure: 1, blurry: 0 } },  // by the server
          excluded: { total: 1, items: [{ task: 2 }] },  // the server reads the scope
        };
        const all = mod.countChecks({ parts, task: null, picks: { picks: [{}, {}] } });
        const findings = { ...parts.findings, counts: { leaks: 0, duplicates: 1, similar: 1 } };
        // read again for the task
        const scoped = {
          ...parts, findings, labelCheck: { ready: true, count: 2 }, health: { ...health, tiles: { odd: 1 } },
        };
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


@needs_node
def test_the_checks_of_a_scope_without_embedded_images_are_not_run_instead_of_zero():
    shown = node_run(
        MODULE,
        """
        const counts = { leaks: 0, duplicates: 0, similar: 0 };
        const parts = { findings: { ready: true, similar_ready: true, counts },
          labelCheck: { ready: true, count: 0 }, health: null, excluded: null };
        const count = (data) =>
          mod.countChecks({ parts, task: 2, picks: { picks: [] }, map: { m: { data } } });
        const bare = count({ ready: true, count: 0, total: 5 });
        const some = count({ ready: true, count: 3, total: 5 });
        const names = ["leaks", "duplicates", "similar", "mislabels", "picks"];
        return { bare: names.map((name) => bare[name]), some: some.leaks };
        """,
    )
    assert shown == {"bare": [None] * 5, "some": 0}
