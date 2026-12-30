from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-groups.js")

PAGE = """
const image = (id, role, state = "active", task = 1) => ({ id, name: `${id}.png`, role,
  image_state: state, task });
const calls = [];
const act = { select: (ids) => calls.push(["select", ids]), excludeRest: (ids) => calls.push(["exclude",
  ids]), trashRest: (ids) => calls.push(["trash", ids]), paint: () => calls.push(["paint"]) };
const CHECKS = ["leaks", "duplicates", "similar"];
const inTask = (group, task) => task === null || group.images.some((row) => row.task === task);
// the answer of the server for a scope, and the groups of the check as read so far
const draw = (raw, check, task = null) => {
  if (raw === null || !raw.ready) {
    return mod.drawGroups({ parts: { findings: raw }, task }, check, act);
  }
  const scope = (name) => (raw[name] ?? []).filter((group) => inTask(group, task));
  const scoped = Object.fromEntries(CHECKS.map((name) => [name, scope(name)]));
  const count = (pick) => Object.fromEntries(CHECKS.map((name) => [name, pick(scoped[name])]));
  const findings = { ...raw, counts: count((groups) => groups.length),
    images: count((groups) => groups.reduce((sum, group) => sum + group.images.length, 0)) };
  const groupList = { check, findings, groups: scoped[check], total: scoped[check].length };
  return mod.drawGroups({ parts: { findings }, task, groupList, keptChoice }, check, act);
};
const keptChoice = new Map();
const buttons = (card) => card.querySelectorAll(".cur-group-actions button");
"""


@needs_node
def test_a_duplicate_card_suggests_the_taught_image_and_hides_or_trashes_the_rest():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const group = { id: "g1", taught: [], measure: [], images: [image("u1", "unlabeled"),
          image("m1", "measure"), image("t1", "taught"), image("x1", "taught", "excluded")] };
        const root = draw({ ready: true, duplicates: [group] }, "duplicates");
        const card = root.querySelector(".cur-group");
        const [select, exclude, trash] = buttons(card);
        select.click();
        exclude.click();
        trash.click();
        return { group: card.getAttribute("data-group"),
          head: card.querySelector(".cur-group-head").textContent,
                 first: card.querySelectorAll("figure")[0].querySelector(".cur-thumb-name").textContent,
                 kept: card.querySelectorAll(".cur-kept").length,
                 badge: card.querySelectorAll("figcaption .cur-kept").length, hint: exclude.title,
                 trashHint: trash.title, pressed: card.querySelector("[aria-pressed=true]").title,
                 toggles: card.querySelectorAll(".cur-thumb-keep").length,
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
    assert shown["trashHint"] == "ui.curation.trash_rest_hint"
    assert shown["pressed"] == "ui.curation.keep_this" and shown["toggles"] == 3  # not the excluded image
    assert shown["calls"] == [
        ["select", ["u1", "m1", "t1", "x1"]],
        ["exclude", ["u1", "m1"]],
        ["trash", ["u1", "m1"]],
    ]


@needs_node
def test_a_click_on_another_thumbnail_makes_it_the_image_that_stays_in_its_place():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const images = [image("t1", "taught"), image("u1", "unlabeled")];
        const group = { id: "g1", taught: [], measure: [], images };
        const findings = { ready: true, duplicates: [group] };
        const first = draw(findings, "duplicates").querySelector(".cur-group");
        first.querySelectorAll(".cur-thumb-keep")[1].click();
        const card = draw(findings, "duplicates").querySelector(".cur-group");
        buttons(card)[1].click();
        const names = card.querySelectorAll(".cur-thumb-name").map((name) => name.textContent);
        const pressed = card.querySelector("[aria-pressed=true]").parentElement;
        return { names, kept: pressed.querySelector(".cur-thumb-name").textContent, calls };
        """,
    )
    assert shown["names"] == ["t1.png", "u1.png"]  # nothing moves under the pointer
    assert shown["kept"] == "u1.png"
    assert shown["calls"] == [["paint"], ["exclude", ["t1"]]]


@needs_node
def test_a_leak_card_uses_the_leak_sentence_and_shows_at_most_six_thumbnails():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const images = ["a", "b", "c", "d", "e", "f", "g", "h"].map((id) => image(id, "taught"));
        const group = { id: "g2", taught: [1, 2], measure: [3], images };
        const root = draw({ ready: true, leaks: [group] }, "leaks");
        const card = root.querySelector(".cur-group");
        return { head: card.querySelector(".cur-group-head").textContent,
                 thumbs: card.querySelectorAll("figure").length,
                   more: card.querySelector("p.muted").textContent };
        """,
    )
    assert shown == {"head": "ui.curation.leak_sentence", "thumbs": 6, "more": "ui.curation.and_more"}


@needs_node
def test_the_rest_buttons_are_disabled_for_one_active_image_and_missing_for_similar_groups():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const single = { id: "g3", taught: [], measure: [], images: [image("a", "taught"), image("b",
          "taught", "excluded")] };
        const dup = draw({ ready: true, duplicates: [single] }, "duplicates");
        const sim = draw({ ready: true, similar_ready: true, similar: [single] }, "similar");
        return { dup: buttons(dup).map((b) => b.disabled), sim: buttons(sim).length,
                 kept: sim.querySelectorAll(".cur-kept, .cur-thumb-keep").length };
        """,
    )
    assert shown == {"dup": [False, True, True], "sim": 1, "kept": 0}


@needs_node
def test_groups_outside_the_task_are_left_out_and_an_empty_check_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const group = { id: "g4", taught: [], measure: [], images: [image("a", "taught", "active", 1)] };
        const findings = { ready: true, similar_ready: true, similar_threshold: 0.9,
          duplicates: [group], similar: [] };
        const inside = draw(findings, "duplicates", 1);
        const outside = draw(findings, "duplicates", 2);
        const similar = draw(findings, "similar");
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
        const text = (findings, check) => draw(findings, check).textContent;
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
        const root = draw(findings, "similar");
        return { head: root.querySelector(".cur-group-head").textContent,
                 total: root.querySelector(".cur-groups-total").textContent,
                 cards: root.querySelectorAll(".cur-group").length };
        """,
    )
    assert shown["head"] == "ui.curation.group_size"
    assert shown["total"] == "ui.curation.groups_total"
    assert shown["cards"] == 2


@needs_node
def test_the_groups_of_a_check_are_read_a_page_at_a_time_for_the_scope_and_an_old_answer_is_dropped():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const data = { groups: [{ id: `g${asked.length}`, images: [] }], groups_total: 2 };
          return { ok: true, status: 200, headers: new Headers(), json: async () => data };
        };
        const findings = { ready: true, counts: { duplicates: 2 }, images: { duplicates: 4 } };
        const s = { project: { id: "p1", type: "detection" }, task: 3, parts: { findings }, groupList: null };
        let wanted = null;
        const first = { ...act, moreGroups: (check) => { wanted = check; } };
        const loading = mod.drawGroups(s, "duplicates", first);
        let painted = 0;
        await mod.moreGroups(s, "duplicates", () => { painted += 1; });
        await mod.moreGroups(s, "duplicates", () => { painted += 1; });
        await mod.moreGroups(s, "duplicates", () => { painted += 1; });  // all read: nothing asked
        const ids = s.groupList.groups.map((group) => group.id);
        s.parts = { findings: { ...findings } };  // a new answer: the list starts again
        const stale = mod.drawGroups(s, "duplicates", { ...act, moreGroups: () => {} }).textContent;
        return { loading: loading.textContent, wanted, painted, ids, asked, stale };
        """,
    )
    assert shown["loading"] == "ui.loading" and shown["wanted"] == "duplicates" and shown["painted"] == 2
    assert shown["ids"] == ["g1", "g2"] and shown["stale"] == "ui.loading"
    assert shown["asked"] == [
        "/api/projects/p1/curation/findings?type=detection&task=3&check=duplicates&offset=0",
        "/api/projects/p1/curation/findings?type=detection&task=3&check=duplicates&offset=1",
    ]


@needs_node
def test_an_unlabeled_image_with_a_suggestion_shows_the_chip_of_data_instead_of_unlabeled():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const guessed = { ...image("u1", "unlabeled"), suggestion: { class_id: "c5", level: "uncertain" } };
        const group = { id: "g1", images: [guessed, image("u2", "unlabeled")] };
        const root = draw({ ready: true, similar_ready: true, similar: [group] }, "similar");
        const captions = [...root.querySelectorAll(".cur-thumb figcaption")];
        return captions.map((c) => [c.querySelector(".suggest-chip") !== null, c.textContent]);
        """,
    )
    assert shown == [[True, "ui.learn.level.uncertain"], [False, "ui.curation.role.unlabeled"]]
