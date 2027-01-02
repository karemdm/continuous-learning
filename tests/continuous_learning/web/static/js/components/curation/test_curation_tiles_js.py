from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "curation-tiles.js")

PAGE = """
// the findings as the server counts them in the scope: groups and their images
const none = { leaks: 0, duplicates: 0, similar: 0 };
const answer = (counts, similarReady = false) => ({ ready: true, similar_ready: similarReady,
  counts: { ...none, ...counts }, images: none });
const noParts = { findings: null, labelCheck: null, health: null, excluded: null };
const makeState = (over = {}) => ({
  check: "leaks",
  task: null,
  getTotal: () => 200,
  picks: null,
  parts: { ...noParts },
  ...over,
});
const draw = (s, picked = []) => {
  const row = document.createElement("div");
  mod.drawTiles(s, row, (check) => picked.push(check));
  return row;
};
const tileOf = (row, check) => row.querySelector(`[data-check="${check}"]`);
"""


@needs_node
def test_a_tile_is_drawn_for_each_check_and_one_with_no_count_shows_a_dash():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const row = draw(makeState());
        const tiles = row.querySelectorAll(".cur-tile");
        const leaks = tileOf(row, "leaks");
        return {
          checks: tiles.map((tile) => tile.getAttribute("data-check")),
          figure: leaks.querySelector(".cur-tile-count").textContent,
          pending: leaks.querySelector(".cur-tile-count").classList.contains("is-pending"),
          label: leaks.querySelector(".cur-tile-label").textContent,
          tone: leaks.getAttribute("data-tone"),
          bar: leaks.querySelector(".cur-tile-bar span").style.cssText,
          unknown: leaks.querySelector(".cur-tile-bar").classList.contains("is-unknown"),
        };
        """,
    )
    assert len(shown["checks"]) == 10
    assert shown["checks"][0] == "leaks"
    assert shown["figure"] == "\u2013"
    assert shown["pending"] is True
    assert shown["label"] == "ui.curation.check.leaks"
    assert shown["tone"] == "neutral"  # no count yet: no alarm colour
    assert shown["bar"] == "inline-size:0%"
    assert shown["unknown"] is True  # no count yet: the empty track is hidden, not read as "none found"


@needs_node
def test_counts_show_with_their_share_of_the_images_and_an_empty_one_is_marked():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const s = makeState({
          getTotal: () => 40,
          parts: {
            ...noParts,
            findings: answer({ leaks: 3 }),
          },
        });
        const row = draw(s);
        const read = (check) => {
          const tile = tileOf(row, check);
          return { figure: tile.querySelector(".cur-tile-count").textContent,
                   empty: tile.classList.contains("is-empty"),
                   bar: tile.querySelector(".cur-tile-bar span").style.cssText,
                   unknown: tile.querySelector(".cur-tile-bar").classList.contains("is-unknown") };
        };
        return { leaks: read("leaks"), duplicates: read("duplicates"), similar: read("similar") };
        """,
    )
    assert shown["leaks"] == {"figure": "3", "empty": False, "bar": "inline-size:8%", "unknown": False}
    assert shown["duplicates"]["figure"] == "0"
    assert shown["duplicates"]["empty"] is True
    assert shown["similar"]["figure"] == "\u2013"


@needs_node
def test_the_scope_narrows_the_count_and_the_share_never_passes_a_hundred():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const parts = { ...noParts, findings: answer({ leaks: 3 }) };
        const scopedParts = { ...noParts, findings: answer({ leaks: 2 }) };  // read again for the task
        const scoped = draw(makeState({ task: 2, parts: scopedParts, getTotal: () => 100 }));
        const crowded = draw(makeState({ parts, getTotal: () => 0 }));
        const figure = (row) => tileOf(row, "leaks").querySelector(".cur-tile-count").textContent;
        return { scoped: figure(scoped), crowded: figure(crowded),
                 bar: tileOf(crowded, "leaks").querySelector(".cur-tile-bar span").style.cssText };
        """,
    )
    assert shown["scoped"] == "2"
    assert shown["crowded"] == "3"
    assert shown["bar"] == "inline-size:100%"


@needs_node
def test_pressing_a_tile_picks_its_check_and_only_the_active_one_is_pressed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const picked = [];
        const row = draw(makeState({ check: "similar" }), picked);
        tileOf(row, "picks").click();
        tileOf(row, "leaks").click();
        return {
          picked,
          pressed: row.querySelectorAll(".cur-tile").filter((t) => t.getAttribute("aria-pressed") === "true")
            .map((t) => t.getAttribute("data-check")),
        };
        """,
    )
    assert shown == {"picked": ["picks", "leaks"], "pressed": ["similar"]}


@needs_node
def test_drawing_again_replaces_the_tiles_instead_of_adding_to_them():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const row = draw(makeState());
        mod.drawTiles(makeState({ check: "odd" }), row, () => {});
        return { count: row.children.length,
                 pressed: tileOf(row, "odd").getAttribute("aria-pressed") };
        """,
    )
    assert shown == {"count": 10, "pressed": "true"}


@needs_node
def test_a_tile_of_groups_tells_in_its_tooltip_how_many_groups_and_images_it_counts():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const findings = answer({ duplicates: 2 });
        const row = draw(makeState({ parts: { ...noParts, findings } }));
        return { duplicates: tileOf(row, "duplicates").title, similar: tileOf(row, "similar").title,
                 blurry: tileOf(row, "blurry").title };
        """,
    )
    assert shown["duplicates"] == "ui.curation.find.duplicates: ui.curation.groups_total"
    assert shown["similar"] == "ui.curation.find.similar: ui.curation.similar_not_ready"
    assert shown["blurry"] == "ui.curation.find.blurry: ui.curation.tile_use"


@needs_node
def test_a_health_tile_says_running_while_the_check_runs_and_the_others_keep_a_dash():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const row = draw(makeState({ healthJob: { id: "j1", state: "running" } }));
        const figure = (check) => tileOf(row, check).querySelector(".cur-tile-count").textContent;
        const busy = tileOf(row, "blurry").getAttribute("aria-busy");
        return { blurry: figure("blurry"), busy, leaks: figure("leaks") };
        """,
    )
    assert shown == {"blurry": "ui.curation.running", "busy": "true", "leaks": "\u2013"}


@needs_node
def test_the_mislabels_tile_says_running_while_the_label_check_job_runs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const checking = { ready: false, reason: "checking", count: 0 };
        const row = draw(makeState({ parts: { ...noParts, labelCheck: checking } }));
        const figure = (check) => tileOf(row, check).querySelector(".cur-tile-count").textContent;
        const busy = tileOf(row, "mislabels").getAttribute("aria-busy");
        return { mislabels: figure("mislabels"), busy, blurry: figure("blurry") };
        """,
    )
    assert shown == {"mislabels": "ui.curation.running", "busy": "true", "blurry": "\u2013"}


@needs_node
def test_the_row_of_tiles_is_busy_only_while_a_check_runs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const job = { id: "j1", state: "running" };
        const running = draw(makeState({ healthJob: job })).getAttribute("aria-busy");
        const idle = draw(makeState()).getAttribute("aria-busy");
        return { running, idle };
        """,
    )
    assert shown == {"running": "true", "idle": None}


@needs_node
def test_a_tile_with_no_count_says_what_gives_it_and_a_check_the_type_lacks_has_no_tile():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const say = (parts, check) => mod.pendingText(makeState({ parts: { ...noParts, ...parts } }), check);
        const embedded = answer({});
        const unsupported = draw(makeState({ parts: { ...noParts, labelCheck: { supported: false } } }));
        const card = draw(makeState({ parts: { ...noParts, findings: embedded } }));
        return {
          picks: say({ findings: embedded }, "picks"),
          health: say({ findings: embedded }, "blurry"),
          few: say({ labelCheck: { supported: true, ready: false, reason: "not_enough" } }, "mislabels"),
          unread: say({}, "leaks"),
          find: tileOf(card, "picks").querySelector(".cur-tile-find").textContent,
          tiles: unsupported.querySelectorAll(".cur-tile").length,
          mislabels: tileOf(unsupported, "mislabels"),
        };
        """,
    )
    assert shown["picks"] == shown["health"] == "ui.curation.tile_use"
    assert shown["few"] == "ui.curation.mislabels_not_enough"
    assert shown["unread"] == "ui.curation.unavailable"
    assert shown["find"] == "ui.curation.tile_use"  # what gives the count, not what the check finds
    assert shown["tiles"] == 9 and shown["mislabels"] is None


@needs_node
def test_the_icon_warns_only_when_a_check_found_something():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const row = draw(makeState({ parts: { ...noParts, findings: answer({ duplicates: 2 }) } }));
        return ["leaks", "duplicates"].map((check) => tileOf(row, check).getAttribute("data-tone"));
        """,
    )
    assert shown == ["neutral", "warn"]


@needs_node
def test_the_checks_waiting_for_the_embeddings_have_no_tile_and_one_line_opens_the_map():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const map = document.createElement("button");
        map.setAttribute("id", "data-tab-map");
        let opened = 0;
        map.addEventListener("click", () => { opened += 1; });
        document.body.append(map);
        const waiting = { ready: false, counts: none, images: none };
        const row = draw(makeState({ parts: { ...noParts, findings: waiting } }));
        const line = row.querySelector(".cur-tiles-embed");
        line.querySelector("button").click();
        return {
          leaks: tileOf(row, "leaks"),
          picks: tileOf(row, "picks"),
          blurry: tileOf(row, "blurry").querySelector(".cur-tile-find").textContent,
          tiles: row.querySelectorAll(".cur-tile").length,
          lines: row.querySelectorAll(".cur-tiles-embed").length,
          names: line.querySelector("p").textContent,
          columns: row.style.getPropertyValue("--cur-cols"),
          opened,
        };
        """,
    )
    assert shown["leaks"] is None and shown["picks"] is None
    assert shown["blurry"] == "ui.curation.tile_use"  # a check with another way to run still says it
    assert shown["tiles"] == 6 and shown["lines"] == 1 and shown["opened"] == 1
    assert shown["columns"] == "3"  # six tiles: two rows of three, none alone
    assert shown["names"] == "ui.curation.tiles_need_embed"


@needs_node
def test_the_tiles_fill_whole_rows_so_none_is_left_alone():
    shown = node_json(MODULE, "tileColumns", "[1, 4, 5, 6, 7, 8, 9, 10].map(tileColumns)")
    assert shown == [1, 4, 5, 3, 4, 4, 3, 5]


@needs_node
def test_the_first_check_shown_is_one_that_found_something_until_a_tile_is_pressed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const waiting = { ready: false, counts: none, images: none };
        const fresh = makeState({ parts: { ...noParts, findings: waiting, excluded: { total: 0 } } });
        draw(fresh);
        const found = makeState({ parts: { ...noParts, findings: answer({ similar: 3 }, true) } });
        draw(found);
        const chosen = makeState({ check: "picks", checkPicked: true, parts: found.parts });
        draw(chosen);
        return [fresh.check, fresh.checkPicked, found.check, found.checkPicked, chosen.check];
        """,
    )
    assert shown == ["excluded", False, "similar", True, "picks"]


@needs_node
def test_a_count_of_groups_made_on_some_images_only_says_on_how_many():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const read = (findings) => {
          const row = draw(makeState({ parts: { ...noParts, findings } }));
          return ["duplicates", "exposure"].map((check) => {
            const tile = tileOf(row, check);
            return [tile.classList.contains("is-partial"), tile.querySelector(".cur-tile-find").textContent];
          });
        };
        const partial = { ...answer({ duplicates: 4 }), covered: 768, scope_images: 2055 };
        const whole = { ...answer({ duplicates: 4 }), covered: 2055, scope_images: 2055 };
        return [read(partial), read(whole)];
        """,
    )
    partial, whole = shown
    assert partial[0] == [True, "ui.curation.tile_partial"]
    assert partial[1][0] is False  # a health check does not read the embeddings
    assert whole[0] == [False, "ui.curation.find.duplicates"]
