# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "curation", "curation-lists.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

PAGE = """
// why a suspect is listed: the probabilities of the check and the classes of its most similar images
const why = { shares: { label: 0.1, suggested: 0.8 }, neighbours: [{ class: "dog" }, { class: "cat" }, { class: "dog" }] };
const calls = [];
const act = {
  select: (ids) => calls.push(["select", ids]),
  pick: (count) => calls.push(["pick", count]), runHealth: () => calls.push(["run"]),
  setLimit: (name, value) => calls.push(["limit", name, value]),
  moreHealth: (check) => calls.push(["more", check]),
  moreMislabels: () => calls.push(["more mislabels"]),
};
const limits = { min_side: 64, max_aspect: 4, min_contrast: 0.02, dark: 0.08, bright: 0.92,
  min_sharpness: 25 };
const state = (parts, extra = {}) => ({ parts, task: null, limits: { ...limits }, picks: null, ...extra });
const names = (root) => root.querySelectorAll(".cur-row-name").map((n) => n.textContent);
"""


@needs_node
def test_mislabel_rows_show_the_image_and_select_it_and_a_stale_check_says_it_is_checked_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const suspects = [
          { id: "a", name: "a.png", task: 1, label: { name: "cat" }, suggested: { name: "dog" }, ...why },
          { id: "b", name: "b.png", task: 2, label: { name: "cat" }, suggested: { name: "dog" }, ...why },
        ];
        const parts = { labelCheck: { supported: true, ready: true, count: 2, suspects } };
        const all = mod.drawMislabels(state(parts), act);
        all.querySelector("button").click();
        const stale = mod.drawMislabels(state({ labelCheck: { ...parts.labelCheck, stale: true } }), act);
        return { all: names(all), src: all.querySelector("img").getAttribute("src"), calls,
          stale: stale.querySelector('[role="status"]').textContent, more: all.querySelectorAll(".cur-rows-more").length };
        """,
    )
    assert shown["all"] == ["a.png", "b.png"]
    assert shown["src"] == "/api/images/a/thumb"
    assert shown["calls"] == [["select", ["a"]]]
    assert shown["stale"] == "ui.curation.mislabels_stale" and shown["more"] == 0  # every suspect is read


@needs_node
def test_mislabels_read_the_next_page_of_the_scope_and_stop_at_the_count():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          asked.push(String(url));
          const suspects = [{ id: "c", name: "c.png", task: 2, label: { name: "cat" }, suggested: { name: "dog" }, ...why }];
          return new Response(JSON.stringify({ supported: true, ready: true, count: 2, suspects }), { headers: { "Content-Type": "application/json" } });
        };
        const first = [{ id: "b", name: "b.png", task: 2, label: { name: "cat" }, suggested: { name: "dog" }, ...why }];
        const s = state({ labelCheck: { supported: true, ready: true, count: 2, suspects: first } }, { task: 2, project: { id: "p1", type: "classification" } });
        const before = mod.drawMislabels(s, act);
        let painted = 0;
        await mod.moreMislabels(s, () => { painted += 1; });
        await mod.moreMislabels(s, () => { painted += 1; });  // all read: nothing more is asked
        return { sentinel: before.querySelectorAll(".cur-rows-more").length, rows: names(mod.drawMislabels(s, act)), asked, painted };
        """,
    )
    assert shown["sentinel"] == 1
    assert shown["rows"] == ["b.png", "c.png"]
    assert shown["painted"] == 1 and len(shown["asked"]) == 1
    assert "offset=1" in shown["asked"][0] and "task=2" in shown["asked"][0]


@needs_node
def test_mislabels_say_why_there_is_nothing_to_show():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const text = (check) => mod.drawMislabels(state({ labelCheck: check }), act).textContent;
        return { missing: text(null), unsupported: text({ supported: false }),
                 embed: text({ supported: true, ready: false, reason: "not_embedded" }),
                 few: text({ supported: true, ready: false, reason: "not_enough" }),
                 checking: text({ supported: true, ready: false, reason: "checking" }),
                 none: text({ supported: true, ready: true, count: 0, suspects: [] }) };
        """,
    )
    assert shown == {
        "missing": "ui.curation.unavailable",
        "unsupported": "ui.curation.mislabels_unsupported",
        "embed": "ui.curation.embed_on_map",
        "few": "ui.curation.mislabels_not_enough",
        "checking": "ui.curation.mislabels_checking",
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
        const health = { ready: true, counts: { blurry: 1 } };
        const loading = mod.drawHealth(state({ health }), "blurry", act);
        const rows = [{ id: "a", name: "a.png", task: 1, issue: "blurry", measures: { sharpness: 4.25 } }];
        const healthList = { tile: "blurry", health, rows, total: 1, failed: false };
        const done = mod.drawHealth(state({ health }, { healthList }), "blurry", act);
        done.querySelector(".cur-row button").click();
        return { waiting: waiting.textContent, calls, rows: names(done), loading: loading.textContent,
          detail: done.querySelector(".cur-row .muted").textContent,
                 sliders: done.querySelectorAll(".cur-slider").length };
        """,
    )
    assert "ui.curation.health_not_run" in shown["waiting"]
    assert "ui.loading" in shown["loading"]
    assert shown["calls"] == [["run"], ["more", "blurry"], ["select", ["a"]]]
    assert shown["rows"] == ["a.png"]
    assert shown["detail"].endswith(("4.2", "4.3"))
    assert shown["sliders"] == 1


@needs_node
def test_a_running_health_check_shows_its_progress_and_the_button_is_off():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const job = { id: "j1", state: "running", progress: { done: 3, total: 9 } };
        const body = mod.drawHealth(state({ health: { ready: false } }, { healthJob: job }), "blurry", act);
        const button = body.querySelector("button");
        return { line: body.querySelector("p").textContent, label: button.textContent, off: button.disabled };
        """,
    )
    assert shown == {
        "line": "ui.curation.health_progress",
        "label": "ui.curation.health_checking",
        "off": True,
    }


@needs_node
def test_a_health_tile_offers_to_check_the_images_added_since_and_shows_a_run_over_its_partial_rows():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const health = { ready: true, measured: 9, total: 12, counts: { blurry: 1 } };
        const healthList = { tile: "blurry", health, rows: [], total: 0, failed: false };
        const idle = mod.drawHealth(state({ health }, { healthList }), "blurry", act);
        idle.querySelector(".cur-run button").click();
        const job = { id: "j1", state: "running", progress: { done: 1, total: 3 } };
        const running = mod.drawHealth(state({ health }, { healthList, healthJob: job }), "blurry", act);
        const all = { ...health, measured: 12 };
        const checked = mod.drawHealth(state({ health: all }, { healthList: { ...healthList, health: all } }), "blurry", act);
        return { idle: idle.querySelector(".cur-run p").textContent, calls,
                 running: running.querySelector(".cur-run p").textContent, off: running.querySelector(".cur-run button").disabled,
                 checked: checked.querySelector(".cur-run") === null };
        """,
    )
    assert shown == {
        "idle": "ui.curation.health_unchecked",
        "calls": [["run"]],
        "running": "ui.curation.health_progress",
        "off": True,
        "checked": True,
    }


@needs_node
def test_a_health_tile_selects_every_image_under_its_limits_from_the_server_not_only_the_rows_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          const query = new URL(String(url), "http://x").searchParams;
          asked.push([query.get("tile"), query.get("ids"), query.get("limit")]);
          const json = async () => ({ rows: [], rows_total: 367, ids: ["a", "b", "c"] });
          return { ok: true, status: 200, json, headers: new Headers() };
        };
        const health = { ready: true, counts: { blurry: 367 } };
        const rows = [{ id: "a", name: "a.png", task: 1, issue: "blurry", measures: { sharpness: 4.25 } }];
        const healthList = { tile: "blurry", health, rows, total: 367, failed: false };
        const body = mod.drawHealth(state({ health }, { healthList, project: { id: "p1" }, task: null }), "blurry", act);
        const all = body.querySelector(".cur-rows").parentNode.children[0];
        all.click();
        await tick();
        return { label: all.textContent, asked, calls };
        """,
    )
    assert shown["label"] == "ui.curation.select_all"
    assert shown["asked"] == [["blurry", "true", "1"]]
    assert shown["calls"][-1] == ["select", ["a", "b", "c"]]


@needs_node
def test_a_threshold_slider_reports_its_name_and_value_and_counts_what_it_finds():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const health = { ready: true, counts: { dark: 1, bright: 0 } };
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
    assert shown["calls"] == [["more", "exposure"], ["limit", "dark", 0.2], ["more", "unusable"]]
    assert shown["line"] == "ui.curation.limit_count"
    assert shown["none"] == 0


@needs_node
def test_health_rows_are_read_a_page_at_a_time_and_a_new_answer_starts_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const asked = [];
        globalThis.fetch = async (url) => {
          const query = new URL(String(url), "http://x").searchParams;
          const offset = Number(query.get("offset"));
          asked.push([query.get("tile"), offset, query.get("task")]);
          const rows = [{ id: `r${offset}`, name: `r${offset}`, issue: "blurry", measures: {} }];
          const json = async () => ({ rows, rows_total: 2 });
          return { ok: true, status: 200, json, headers: new Headers() };
        };
        const s = state({ health: { ready: true } }, { project: { id: "p1" }, task: 2, healthList: null });
        let painted = 0;
        await mod.moreHealth(s, "blurry", () => { painted += 1; });
        const first = s.healthList.rows.length;
        await mod.moreHealth(s, "blurry", () => { painted += 1; });
        await mod.moreHealth(s, "blurry", () => { painted += 1; });  // all read: nothing more to ask
        const body = mod.drawHealth(s, "blurry", act);
        s.parts = { health: { ready: true } };  // a new answer (other thresholds)
        await mod.moreHealth(s, "blurry", () => { painted += 1; });
        const more = body.querySelectorAll(".cur-rows-more").length;
        return { asked, first, painted, rows: names(body), more,
                 again: s.healthList.rows.map((r) => r.id) };
        """,
    )
    assert shown["asked"] == [["blurry", 0, "2"], ["blurry", 1, "2"], ["blurry", 0, "2"]]
    assert shown["first"] == 1
    assert shown["painted"] == 3
    assert shown["rows"] == ["r0", "r1"]
    assert shown["more"] == 0  # no marker once every row is read
    assert shown["again"] == ["r0"]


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
def test_picks_offer_no_count_before_the_embeddings_exist():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const drawn = mod.drawPicks(state({ findings: { ready: false } }), act);
        return { inputs: drawn.querySelectorAll("input, button").length, text: drawn.textContent };
        """,
    )
    assert shown["inputs"] == 0 and "ui.curation.embed_on_map" in shown["text"]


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


@needs_node
def test_a_mislabel_row_says_why_with_the_probabilities_and_the_most_similar_images():
    book = {"ui.curation.mislabel_detail": texts("en")["ui.curation.mislabel_detail"]}
    shown = dom_run(
        MODULE,
        PAGE
        + "const book = "
        + json.dumps(book)
        + """;
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => book });
        const i18n = await import("""
        + I18N_URL
        + """);
        await i18n.setLanguage("en", false);
        const suspect = { id: "a", name: "a.png", task: 1, label: { name: "cat" }, suggested: { name: "dog" }, ...why };
        const parts = { labelCheck: { supported: true, ready: true, count: 1, suspects: [suspect] } };
        return mod.drawMislabels(state(parts), act).querySelector(".cur-rows li").textContent;
        """,
    )
    assert "dog 80% and cat 10%" in shown and "dog in 2 of the 3 most similar images" in shown
