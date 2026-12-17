from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "text-search.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const OPTIONS = "GET /api/projects/p1/search/text/options";
const SEARCH = "POST /api/projects/p1/search/text";
const option = (component, over = {}) => ({ component, name: { en: component.toUpperCase() }, images: 10,
  embedded: 10, download_bytes: 0, ...over });
const serveOptions = (list, fallback = list[0]?.component) => { routes[OPTIONS] = { options: list,
  default: fallback }; };
const found = (ids) => ({ ready: true, results: ids.map((id) => ({ id })) });
const build = async (over = {}) => {
  const log = { results: [], clears: 0, options: [] };
  const search = mod.createTextSearch({
    projectId: "p1", idPrefix: "ts", signal: new AbortController().signal,
    onResults: (ids, query) => log.results.push([ids, query]), onClear: () => { log.clears += 1; },
    onOptions: over.onOptions ?? null,
  });
  document.body.append(search.element);
  document.body.append(search.status);
  await settle();
  return { search, log };
};
const input = () => document.body.querySelector("#ts-input");
const line = (search) => search.status.querySelector(".text-search-text").textContent;
const key = (name, extra = {}) => Object.assign(new Event("keydown", { cancelable: true, bubbles: true }),
  { key: name, ...extra });
const submit = async (text) => { input().value = text; input().dispatchEvent(key("Enter")); await settle(); };
"""


@needs_node
def test_with_two_or_more_backbones_the_select_shows_the_saved_one_and_choosing_keeps_it_for_the_project():
    code = (
        SETUP
        + """
        serveOptions([option("clip"), option("siglip")]);
        localStorage.setItem("cl.text_search_backbone.p1", "siglip");
        const { search } = await build();
        const select = search.element.querySelector("select");
        const start = [select.hidden, select.querySelectorAll("option").map((o) => o.textContent),
          select.value];
        select.value = "clip";
        select.dispatchEvent(new Event("change"));
        return [start, localStorage.getItem("cl.text_search_backbone.p1")];
        """
    )
    start, kept = dom_run(MODULE, code)
    assert start == [False, ["CLIP", "SIGLIP"], "siglip"] and kept == "clip"


@needs_node
def test_a_single_backbone_hides_the_select_and_the_screen_menu_receives_the_options_when_it_asks():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        const single = await build();
        const hiddenOne = single.search.element.querySelector("select").hidden;
        serveOptions([option("clip"), option("siglip")], "siglip");
        const heard = [];
        const menu = await build({ onOptions: (options, chosen) => heard.push([options.length, chosen]) });
        return [hiddenOne, menu.search.element.querySelector("select").hidden, heard.at(-1)];
        """
    )
    assert dom_run(MODULE, code) == [True, True, [2, "siglip"]]


@needs_node
def test_enter_ranks_the_images_by_the_text_and_hands_the_ids_to_the_screen():
    code = (
        SETUP
        + """
        serveOptions([option("clip"), option("siglip")]);
        routes[SEARCH] = found(["i3", "i1"]);
        const { search, log } = await build();
        await submit("  red flower ");
        return { body: calls.at(-1).body, results: log.results, text: search.text(), line: line(search),
                 hidden: search.status.hidden, tone: search.status.dataset.tone };
        """
    )
    result = dom_run(MODULE, code)
    assert result["body"] == {"query": "red flower", "component": "clip", "consent": False, "limit": 100}
    assert result["results"] == [[["i3", "i1"], "red flower"]] and result["text"] == "red flower"
    assert result["line"] == "ui.text_search.note" and result["hidden"] is False and result["tone"] == "muted"


@needs_node
def test_a_search_with_no_match_says_so_and_a_project_not_ready_hands_nothing_over():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = found([]);
        const { search, log } = await build();
        await submit("nothing");
        const none = [line(search), log.results.length];
        routes[SEARCH] = { ready: false, reason: "no_images" };
        await submit("again");
        return [none, line(search), log.results.length];
        """
    )
    assert dom_run(MODULE, code) == [["ui.text_search.no_results", 1], "ui.text_search.no_images", 1]


@needs_node
def test_enter_on_an_empty_box_asks_for_a_text_or_clears_results_that_are_shown():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = found(["i1"]);
        const { search, log } = await build();
        await submit("   ");
        const asked = [line(search), calls.filter((call) => call.method === "POST").length];
        await submit("flower");
        await submit("");
        return [asked, log.clears, search.text(), search.status.hidden];
        """
    )
    assert dom_run(MODULE, code) == [["ui.text_search.empty", 0], 1, "", True]


@needs_node
def test_escape_clears_the_search_and_stops_the_key_from_reaching_the_screen_behind():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = found(["i1"]);
        const { search, log } = await build();
        await submit("flower");
        const esc = key("Escape");
        input().dispatchEvent(esc);
        const idle = key("Escape");
        input().dispatchEvent(idle);
        return [log.clears, input().value, search.text(), esc.defaultPrevented, idle.defaultPrevented];
        """
    )
    assert dom_run(MODULE, code) == [1, "", "", True, False]


@needs_node
def test_reset_empties_the_search_without_telling_the_screen_and_say_writes_a_line():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = found(["i1"]);
        const { search, log } = await build();
        await submit("flower");
        search.reset();
        const reset = [log.clears, search.text(), search.status.hidden];
        search.say("ui.some.line");
        return [reset, line(search), search.status.hidden];
        """
    )
    assert dom_run(MODULE, code) == [[0, "", True], "ui.some.line", False]


@needs_node
def test_a_missing_embedding_queues_a_job_that_is_followed_and_the_search_repeated_when_it_ends():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        const answers = [{ ready: false, job: { id: "j1", state: "queued" } }, found(["i7"])];
        routes[SEARCH] = () => answers.shift();
        routes["GET /api/jobs/j1"] = { id: "j1", state: "done" };
        const { search, log } = await build();
        input().value = "flower";
        input().dispatchEvent(key("Enter"));
        await settle();
        const waiting = [line(search), search.status.getAttribute("aria-busy")];
        await new Promise((done) => setTimeout(done, 900));
        await settle();
        return { waiting, results: log.results,
          options: calls.filter((c) => c.path.endsWith("/options")).length,
                 posts: calls.filter((c) => c.method === "POST").length };
        """
    )
    result = dom_run(MODULE, code)
    assert result["waiting"] == ["ui.text_search.queued", "true"]
    assert result["results"] == [[["i7"], "flower"]] and result["options"] == 2 and result["posts"] == 2


@needs_node
def test_a_failed_or_cancelled_job_is_told_in_the_line_and_no_results_are_shown():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = { ready: false, job: { id: "j1", state: "failed", error_code: "boom" } };
        const failed = await build();
        await submit("flower");
        const one = [line(failed.search), failed.search.status.dataset.tone, failed.log.results.length];
        routes[SEARCH] = { ready: false, job: { id: "j1", state: "cancelled" } };
        await submit("flower");
        return [one, line(failed.search)];
        """
    )
    one, cancelled = dom_run(MODULE, code)
    assert one == ["error.unknown", "danger", 0] and cancelled == "ui.text_search.cancelled"


@needs_node
def test_a_refused_search_is_written_in_the_line_as_an_error_and_shows_nothing():
    code = (
        SETUP
        + """
        serveOptions([option("clip")]);
        routes[SEARCH] = { status: 400, data: { code: "boom", detail: "too long" } };
        const { search, log } = await build();
        await submit("flower");
        return [line(search), search.status.dataset.tone, log.results.length];
        """
    )
    assert dom_run(MODULE, code) == ["too long", "danger", 0]


@needs_node
def test_picking_a_backbone_from_the_screen_menu_searches_again_when_results_are_shown():
    code = (
        SETUP
        + """
        serveOptions([option("clip"), option("siglip")]);
        routes[SEARCH] = found(["i1"]);
        const { search } = await build();
        await submit("flower");
        search.pick("siglip");
        await settle();
        return [calls.filter((call) => call.method === "POST").map((call) => call.body.component),
                localStorage.getItem("cl.text_search_backbone.p1")];
        """
    )
    assert dom_run(MODULE, code) == [["clip", "siglip"], "siglip"]
