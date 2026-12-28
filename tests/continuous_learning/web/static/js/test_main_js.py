"""Checks of static/js/main.js: the router and the views it shows."""

import json

import pytest
from tests.continuous_learning.web.dom_stub import dom_run, js_url, page_script
from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import first_modules


@pytest.mark.parametrize(
    ("path", "kind"),
    [("/static/js/main.js", "text/javascript"), ("/static/css/app.css", "text/css")],
)
def test_static_files_have_the_type_a_browser_needs(client, path, kind):
    # a browser refuses a module script that is not served as JavaScript
    assert client.get(path).headers["content-type"].startswith(kind)


# The application booted on an address (``boot(hash, routes)``), with the English texts and a project "Cats".
BOOT = r"""
const CATS = { id: "p0001", name: "Cats", type: "classification", types: ["classification"], classes: [] };
const errors = [];
process.on("unhandledRejection", (e) => errors.push(String(e?.stack ?? e).slice(0, 300)));
const MISSING = { status: 404, json: { code: "not_found" } };
let held = [];  // the answers kept back until the test releases them; then they come at once
const hold = (answer = MISSING) => () => (held === null
  ? answer : new Promise((done) => held.push(() => done(answer))));
const release = () => { held.forEach((done) => done()); held = null; };
const settle = async () => { for (let k = 0; k < 20; k++) await tick(); };
const boot = async (hash, routes = {}) => {
  buildPage();
  localStorage.setItem("cl.lang", "en");
  location.at = hash;
  mockApi({ "/api/i18n/*": TEXTS, "/api/projects/p0001": CATS, ...routes });
  const main = await load();
  await settle();
  return main;
};
const view = () => document.querySelector("#view > .view-page");
const ids = (node) => node.querySelectorAll("[id]").map((n) => n.id);
"""


def main_run(script):
    """Boot ``main.js`` on the page of the browser and run a script after it."""
    head = f"const TEXTS = {json.dumps(texts('en'))};\nconst HOTKEYS = {js_url('shell', 'hotkeys.js')};\n"
    return dom_run(("main.js",), head + page_script() + BOOT + script, late=True)


def test_the_data_stylesheet_is_in_the_page(client):
    assert "/static/css/data.css" in client.get("/").text


@pytest.mark.parametrize(
    ("section", "template"),
    [
        ("overview", "view-project"),
        ("data", "view-data"),
        ("label", "view-label"),
        ("models", "view-models"),
        ("evaluate", "view-evaluate"),
        ("settings", "view-project"),
    ],
)
def test_each_section_of_a_project_is_drawn_from_its_own_template(section, template):
    drawn, expected, area, errors = main_run(
        f"""
        await boot("#/p/p0001/{section}");
        const first = (node) => node.querySelectorAll("[id]").slice(0, 3).map((n) => n.id);
        const source = document.getElementById("{template}").content;
        return [first(view()), first(source), document.body.dataset.area, errors];
        """
    )
    assert drawn == expected and drawn
    assert area == section
    assert errors == []


def test_label_opens_on_a_job_from_the_address():
    asked = main_run(
        """
        await boot("#/p/p0001/label/1/2");
        return calls.map((call) => call.url).filter((url) => url.includes("/tasks/1"));
        """
    )
    assert asked and asked[0].startswith("/api/projects/p0001/tasks/1?")


def test_the_title_is_the_new_section_and_the_page_shows_a_placeholder_while_the_project_is_read():
    reading, read, project_page = main_run(
        """
        await boot("#/p/p0001/evaluate", { "/api/projects/p0001": hold(CATS) });
        const busy = () => document.getElementById("view").getAttribute("aria-busy");
        const reading = [document.title, busy()];
        release();
        await settle();
        const read = [document.title, busy()];
        held = [];
        calls.length = 0;
        mockApi({ "/api/i18n/*": TEXTS, "/api/projects/p0001": CATS, "/api/projects/p0001/*": hold() });
        location.hash = "#/p/p0001/overview";
        await settle();
        const loading = () => view().querySelector("#project-loading").getAttribute("aria-busy");
        const during = loading();
        release();
        await settle();
        return [reading, read, [during, loading()]];
        """
    )
    assert reading == ["Evaluate · Continuous Learning", "true"]
    assert read == ["Evaluate · Cats · Continuous Learning", None]
    assert project_page == ["true", None]  # the Overview shows its own placeholder until its parts are read


def test_a_reload_shows_the_shape_of_the_page_at_once_and_never_a_bare_title():
    # the template of Label was drawn before its script was read: a bare title for up to a second
    during, after = main_run(
        """
        await boot("#/p/p0001/label", { "/api/projects/p0001": hold(CATS) });
        const host = document.getElementById("view");
        const title = () => host.querySelector("h1")?.textContent ?? null;
        const shown = () => [Boolean(host.querySelector(".models-skeleton")), title()];
        const during = shown();
        release();
        await settle();
        return [during, shown()[1]];
        """
    )
    assert during == [True, None]
    assert after == "Label"
    source = read_static("js", "main.js")
    render = source[source.index("async function renderRoute") :]
    assert render.index("await readPage(id, turn)") < render.index("view.replaceChildren(page)")


def test_a_page_left_behind_never_draws_its_placeholder_over_the_page_on_screen():
    # Back, Forward, Back quickly: the render left behind showed its placeholder over Label, then took it away
    drawn, busy = main_run(
        """
        await boot("#/p/p0001/label", { "/api/projects/p0002": hold({ ...CATS, id: "p0002" }) });
        const clock = fakeClock();
        location.hash = "#/p/p0002/data";  // its project is still being read
        await settle();
        location.hash = "#/p/p0001/label";
        await settle();
        await clock.advance(1000);  // the placeholder of Data was due after 150 ms
        const host = document.getElementById("view");
        const shown = [host.children.map((child) => child.className), host.getAttribute("aria-busy")];
        release();
        await settle();
        return shown;
        """
    )
    assert drawn == ["view-page"]
    assert busy is None


def test_evaluate_is_drawn_again_when_the_language_changes_and_data_is_not():
    """The router draws Evaluate again with the new language, as its script writes the body."""
    evaluate, data = main_run(
        """
        const redrawn = async (hash) => {
          location.hash = hash;
          await settle();
          const page = view();
          document.dispatchEvent(new CustomEvent("cl:language"));
          await settle();
          return view() !== page;
        };
        await boot("#/projects");
        return [await redrawn("#/p/p0001/evaluate"), await redrawn("#/p/p0001/data")];
        """
    )
    assert evaluate is True and data is False


def test_the_type_switcher_is_drawn_again_when_the_types_of_the_project_change():
    read_again = main_run(
        """
        await boot("#/p/p0001/evaluate");
        const types = () => calls.filter((call) => call.url === "/api/projects/p0001/types").length;
        const before = types();
        document.dispatchEvent(new CustomEvent("cl:types", { detail: { projectId: "p0001" } }));
        await settle();
        return types() - before;
        """
    )
    assert read_again == 1


def test_the_type_switcher_follows_the_language_on_data_which_is_not_drawn_again():
    # Data and Label translate themselves; the switcher of the top bar kept the old words until a reload
    read_again = main_run(
        """
        await boot("#/p/p0001/data");
        const types = () => calls.filter((call) => call.url === "/api/projects/p0001/types").length;
        const before = types();
        document.dispatchEvent(new CustomEvent("cl:language"));
        await settle();
        return types() - before;
        """
    )
    assert read_again == 1


def test_an_unreachable_app_is_not_shown_as_a_missing_project():
    # any failure to read the project said "Project not found", with no way to try again
    offline, retried, missing, sections = main_run(
        """
        let reachable = false;
        await boot("#/p/p0001/evaluate", { "/api/projects/p0001": () => {
          if (!reachable) throw new TypeError("Failed to fetch");
          return CATS;
        } });
        const offline = [ids(view()), document.title];
        reachable = true;
        view().querySelector("[data-retry]").click();
        await settle();
        const retried = ids(view()).slice(0, 2);
        location.hash = "#/p/p0002/evaluate";
        await settle();
        const retry = (name) => document.getElementById(`view-${name}`).content
          .querySelector(`#${name}-error-text`).closest("section").querySelectorAll("[data-retry]").length;
        return [offline, retried, ids(view()), ["data", "label", "models", "evaluate"].map(retry)];
        """
    )
    assert offline == [["offline-text"], "Could not open the project · Continuous Learning"]
    assert retried == ["evaluate-loading", "evaluate-error"]
    assert missing == ["notfound-text", "notfound-trash"]
    assert all(sections)  # each section offers to try again when it could not be read


def test_the_palette_offers_activity_new_project_import_and_learn_and_suggest():
    commands = main_run(
        """
        await boot("#/p/p0001/overview");  // import and learn are offered inside a project
        return (await import(HOTKEYS)).listCommands().map((command) => command.id);
        """
    )
    assert {"go.activity", "go.trash", "project.new", "project.import", "project.learn"} <= set(commands)


def test_the_first_screen_loads_the_shell_and_the_projects_page_only():
    # the whole application (about 230 modules) was read before the projects list could draw
    shell = first_modules()
    assert {module for module in shell if module.startswith("js/pages/")} == {"js/pages/projects.js"}
    assert len(shell) < 100


def test_a_page_asks_at_once_for_the_modules_the_server_listed_and_only_the_first_time():
    # the modules of Label were found one level of imports at a time after the page module arrived
    links = main_run(
        """
        document.head = document.createElement("head");
        document.documentElement.append(document.head);
        const list = document.createElement("script");
        list.id = "page-modules";
        const label = ["js/components/a.js", "js/components/b.js"];
        list.textContent = JSON.stringify({ "js/pages/label.js": label });
        document.head.append(list);
        const asked = () => document.head.querySelectorAll("link")
          .map((link) => [link.rel, link.href.split("/static/").pop()]);
        await boot("#/p/p0001/overview");
        const before = asked();
        for (const section of ["label", "overview", "label"]) {
          location.hash = `#/p/p0001/${section}`;
          await settle();
        }
        return [before, asked()];
        """
    )
    assert links == [[], [["modulepreload", "js/components/a.js"], ["modulepreload", "js/components/b.js"]]]


def test_while_another_project_is_read_the_sidebar_and_the_breadcrumb_already_follow_the_address():
    # they showed the project before (its name, its letter, its section) until the new one was read
    during, after = main_run(
        """
        const dogs = { ...CATS, id: "p0002", name: "Dogs" };
        await boot("#/p/p0001/label", { "/api/projects/p0002": hold(dogs) });
        const shown = () => [
          [...document.querySelectorAll("#breadcrumb .crumb-text")].map((crumb) => crumb.textContent),
          document.getElementById("project-dot").textContent,
          document.body.dataset.area,
          document.querySelector('[data-section="data"]').getAttribute("href"),
        ];
        location.hash = "#/p/p0002/data";
        await settle();
        const during = shown();
        release();
        await settle();
        return [during, shown()];
        """
    )
    assert during == [["Projects", "Data"], "", "data", "#/p/p0002/data"]
    assert after == [["Projects", "Dogs", "Data"], "D", "data", "#/p/p0002/data"]
