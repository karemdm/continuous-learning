from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-groups.js")

PAGE = """
const image = (id, role, state = "active", task = 1) => ({ id, name: `${id}.png`, role,
  image_state: state, task });
const calls = [];
const act = { select: (ids) => calls.push(["select", ids]), excludeRest: (ids) => calls.push(["exclude",
  ids]) };
const state = (findings, task = null) => ({ parts: { findings }, task });
const buttons = (card) => card.querySelectorAll("button");
"""


@needs_node
def test_a_duplicate_card_keeps_the_taught_image_and_excludes_the_rest():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const group = { id: "g1", taught: [], measure: [], images: [image("u1", "unlabeled"),
          image("m1", "measure"), image("t1", "taught"), image("x1", "taught", "excluded")] };
        const root = mod.drawGroups(state({ ready: true, duplicates: [group] }), "duplicates", act);
        const card = root.querySelector(".cur-group");
        const [select, exclude] = buttons(card);
        select.click();
        exclude.click();
        return { group: card.getAttribute("data-group"),
          head: card.querySelector(".cur-group-head").textContent,
                 first: card.querySelectorAll("figure")[0].querySelector(".cur-thumb-name").textContent,
                 kept: card.querySelectorAll(".cur-kept").length,
                 badge: card.querySelectorAll("figcaption .cur-kept").length, hint: exclude.title,
                   excluded: card.querySelectorAll(".is-excluded").length,
                 calls };
        """,
    )
    assert shown["group"] == "g1"
    assert shown["head"] == "ui.curation.duplicate_size"
    assert shown["first"] == "t1.png"
    assert shown["kept"] == 1 and shown["badge"] == 0  # on the picture, so every caption has one chip
    assert shown["hint"] == "ui.curation.exclude_rest_hint"
    assert shown["excluded"] == 1
    assert shown["calls"] == [["select", ["u1", "m1", "t1", "x1"]], ["exclude", ["u1", "m1"]]]


@needs_node
def test_a_leak_card_uses_the_leak_sentence_and_shows_at_most_six_thumbnails():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const images = ["a", "b", "c", "d", "e", "f", "g", "h"].map((id) => image(id, "taught"));
        const group = { id: "g2", taught: [1, 2], measure: [3], images };
        const root = mod.drawGroups(state({ ready: true, leaks: [group] }), "leaks", act);
        const card = root.querySelector(".cur-group");
        return { head: card.querySelector(".cur-group-head").textContent,
                 thumbs: card.querySelectorAll("figure").length,
                   more: card.querySelector("p.muted").textContent };
        """,
    )
    assert shown == {"head": "ui.curation.leak_sentence", "thumbs": 6, "more": "ui.curation.and_more"}


@needs_node
def test_exclude_rest_is_disabled_for_one_active_image_and_missing_for_similar_groups():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const single = { id: "g3", taught: [], measure: [], images: [image("a", "taught"), image("b",
          "taught", "excluded")] };
        const dup = mod.drawGroups(state({ ready: true, duplicates: [single] }), "duplicates", act);
        const sim = mod.drawGroups(state({ ready: true, similar_ready: true, similar: [single] }),
          "similar", act);
        return { dup: buttons(dup).map((b) => b.disabled), sim: buttons(sim).length };
        """,
    )
    assert shown == {"dup": [False, True], "sim": 1}


@needs_node
def test_groups_outside_the_task_are_left_out_and_an_empty_check_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const group = { id: "g4", taught: [], measure: [], images: [image("a", "taught", "active", 1)] };
        const findings = { ready: true, similar_ready: true, similar_threshold: 0.9,
          duplicates: [group], similar: [] };
        const inside = mod.drawGroups(state(findings, 1), "duplicates", act);
        const outside = mod.drawGroups(state(findings, 2), "duplicates", act);
        const similar = mod.drawGroups(state(findings), "similar", act);
        return { inside: inside.querySelectorAll(".cur-group").length, outside: outside.textContent,
                 similar: similar.textContent };
        """,
    )
    assert shown == {"inside": 1, "outside": "ui.curation.none_found", "similar": "ui.curation.similar_none"}


@needs_node
def test_findings_that_cannot_be_read_or_are_not_ready_give_a_sentence():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const text = (findings, check) => mod.drawGroups(state(findings), check, act).textContent;
        return { missing: text(null, "leaks"), waiting: text({ ready: false }, "leaks"),
                 similar: text({ ready: true, similar_ready: false }, "similar") };
        """,
    )
    assert shown == {
        "missing": "ui.curation.unavailable",
        "waiting": "ui.curation.embed_on_map",
        "similar": "ui.curation.similar_not_ready",
    }


@needs_node
def test_similar_groups_look_alike_and_the_list_says_how_many_groups_and_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const groups = [{ id: "s1", images: [image("a", "taught"), image("b", "taught")] },
          { id: "s2", images: [image("c", "taught"), image("d", "taught"), image("e", "taught")] }];
        const findings = { ready: true, similar_ready: true, similar: groups };
        const root = mod.drawGroups(state(findings), "similar", act);
        return { head: root.querySelector(".cur-group-head").textContent,
                 total: root.querySelector(".cur-groups-total").textContent,
                 cards: root.querySelectorAll(".cur-group").length };
        """,
    )
    assert shown["head"] == "ui.curation.group_size"
    assert shown["total"] == "ui.curation.groups_total"
    assert shown["cards"] == 2
