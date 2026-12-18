from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-lists.js")

PAGE = """
const calls = [];
const act = {
  select: (ids) => calls.push(["select", ids]), restore: (ids) => calls.push(["restore", ids]),
  pick: (count) => calls.push(["pick", count]), runHealth: () => calls.push(["run"]),
  setLimit: (name, value) => calls.push(["limit", name, value]),
};
const limits = { min_side: 64, max_aspect: 4, min_contrast: 0.02, dark: 0.08, bright: 0.92,
  min_sharpness: 25 };
const state = (parts, extra = {}) => ({ parts, task: null, limits: { ...limits }, picks: null, ...extra });
const names = (root) => root.querySelectorAll(".cur-row-name").map((n) => n.textContent);
"""


@needs_node
def test_mislabel_rows_show_the_image_and_select_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const suspects = [
          { id: "a", name: "a.png", task: 1, label: { name: "cat" }, suggested: { name: "dog" } },
          { id: "b", name: "b.png", task: 2, label: { name: "cat" }, suggested: { name: "dog" } },
        ];
        const parts = { labelCheck: { supported: true, ready: true, suspects } };
        const all = mod.drawMislabels(state(parts), act);
        all.querySelector("button").click();
        const one = mod.drawMislabels(state(parts, { task: 2 }), act);
        return { all: names(all), one: names(one), src: all.querySelector("img").getAttribute("src"),
          calls };
        """,
    )
    assert shown["all"] == ["a.png", "b.png"]
    assert shown["one"] == ["b.png"]
    assert shown["src"] == "/api/images/a/thumb"
    assert shown["calls"] == [["select", ["a"]]]


@needs_node
def test_mislabels_say_why_there_is_nothing_to_show():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const text = (check) => mod.drawMislabels(state({ labelCheck: check }), act).textContent;
        return { missing: text(null), unsupported: text({ supported: false }),
                 embed: text({ supported: true, ready: false, reason: "not_embedded" }),
                 few: text({ supported: true, ready: false, reason: "few" }),
                 none: text({ supported: true, ready: true, suspects: [] }) };
        """,
    )
    assert shown == {
        "missing": "ui.curation.unavailable",
        "unsupported": "ui.curation.mislabels_unsupported",
        "embed": "ui.curation.embed_on_map",
        "few": "ui.curation.mislabels_not_enough",
        "none": "ui.curation.none_found",
    }


@needs_node
def test_health_offers_to_run_when_it_has_not_run_and_lists_findings_after():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const waiting = mod.drawHealth(state({ health: { ready: false } }), "blurry", act);
        waiting.querySelector("button").click();
        const health = { ready: true, findings: { blurry: [{ id: "a", name: "a.png", task: 1,
          measures: { sharpness: 4.25 } }] } };
        const done = mod.drawHealth(state({ health }), "blurry", act);
        done.querySelector(".cur-row button").click();
        return { waiting: waiting.textContent, calls, rows: names(done),
          detail: done.querySelector(".cur-row .muted").textContent,
                 sliders: done.querySelectorAll(".cur-slider").length };
        """,
    )
    assert "ui.curation.health_not_run" in shown["waiting"]
    assert shown["calls"] == [["run"], ["select", ["a"]]]
    assert shown["rows"] == ["a.png"]
    assert shown["detail"].endswith(("4.2", "4.3"))
    assert shown["sliders"] == 1


@needs_node
def test_a_threshold_slider_reports_its_name_and_value_and_counts_what_it_finds():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const health = { ready: true, findings: { dark: [{ id: "a", name: "a", task: 1, measures: {} }],
                                                     bright: [] } };
        const body = mod.drawHealth(state({ health }), "exposure", act);
        const sliders = body.querySelectorAll(".cur-slider");
        const dark = sliders[0].querySelector("input");
        dark.value = "0.2";
        dark.dispatchEvent(new Event("change", { bubbles: true }));
        return { count: sliders.length, calls,
          line: sliders[0].querySelector(".cur-slider-count").textContent,
                 none: mod.drawHealth(state({ health }), "unusable",
                   act).querySelectorAll(".cur-slider").length };
        """,
    )
    assert shown["count"] == 2
    assert shown["calls"] == [["limit", "dark", 0.2]]
    assert shown["line"] == "ui.curation.limit_count"
    assert shown["none"] == 0


@needs_node
def test_picks_ask_for_a_clamped_count_and_list_the_images_picked():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const blank = mod.drawPicks(state({}), act);
        const input = blank.querySelector("input");
        input.setAttribute("value", "9000");
        input.value = "9000";
        blank.querySelector("button").click();
        input.value = "";
        blank.querySelector("button").click();
        const picks = { ready: true, picks: [{ id: "a", name: "a.png", distance: 0.5 }, { id: "b",
          name: "b.png", distance: 0.25 }] };
        const ready = mod.drawPicks(state({}, { picks }), act);
        ready.querySelectorAll("button")[1].click();
        return { calls, none: blank.querySelectorAll(".cur-row").length, rows: names(ready),
                 notReady: mod.drawPicks(state({}, { picks: { ready: false, reason: "not_embedded" } }),
                   act).textContent };
        """,
    )
    assert shown["calls"] == [["pick", 500], ["pick", 20], ["select", ["a", "b"]]]
    assert shown["none"] == 0
    assert shown["rows"] == ["a.png", "b.png"]
    assert "ui.curation.embed_on_map" in shown["notReady"]


@needs_node
def test_excluded_images_can_be_restored_one_by_one_within_the_scope():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const excluded = { items: [{ id: "a", name: "a.png", task: 1 }, { id: "b", name: "b.png",
          task: 2 }] };
        const list = mod.drawExcluded(state({ excluded }, { task: 2 }), act);
        list.querySelector("button").click();
        return { rows: names(list), calls,
                 empty: mod.drawExcluded(state({ excluded }, { task: 9 }), act).textContent,
                 missing: mod.drawExcluded(state({ excluded: null }), act).textContent };
        """,
    )
    assert shown["rows"] == ["b.png"]
    assert shown["calls"] == [["restore", ["b"]]]
    assert shown["empty"] == "ui.curation.none_excluded"
    assert shown["missing"] == "ui.curation.unavailable"


@needs_node
def test_picks_explain_their_scale_and_say_the_distance_to_what_came_before_them():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const picks = { ready: true, taught: 0, picks: [{ id: "a", name: "a.png", distance: 1 },
          { id: "b", name: "b.png", distance: 0.4 }] };
        const drawn = mod.drawPicks(state({}, { picks }), act);
        return { scale: drawn.querySelector(".cur-picks-scale").textContent,
                 styled: drawn.querySelector("input").classList.contains("input"),
                 lines: [mod.pickDistanceText(1, 0, false), mod.pickDistanceText(0.4, 1, false),
                         mod.pickDistanceText(0.4, 0, true)] };
        """,
    )
    assert shown["scale"] == "ui.curation.picks_scale"
    assert shown["styled"] is True
    assert shown["lines"] == [
        "ui.curation.pick_first",
        "ui.curation.pick_distance_picks",
        "ui.curation.pick_distance",
    ]
