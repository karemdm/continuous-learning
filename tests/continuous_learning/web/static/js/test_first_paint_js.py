import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

MODULE = ("first-paint.js",)
SCRIPT_URL = json.dumps(STATIC_DIR.joinpath("js", "first-paint.js").as_uri())

SETUP = f"""
const {{ createRequire }} = await import("node:module");
const {{ fileURLToPath }} = await import("node:url");
const file = fileURLToPath({SCRIPT_URL});
const require = createRequire(file);
const root = document.documentElement;
const browser = {{ languages: ["en-US"], wide: true }};
const languages = () => ({{ languages: browser.languages }});
Object.defineProperty(globalThis, "navigator", {{ configurable: true, get: languages }});
globalThis.matchMedia = (query) => ({{ matches: browser.wide, media: query }});
root.dataset.defaultLang = "en";
const load = () => {{
  for (const key of ["theme", "sidebar", "langPending"]) delete root.dataset[key];
  delete require.cache[file];  // the script runs again at every load, as on every page
  require(file);
  const {{ theme = null, sidebar = null }} = root.dataset;
  return {{ theme, sidebar, pending: "langPending" in root.dataset }};
}};
"""


@needs_node
def test_a_saved_dark_or_light_choice_is_set_on_the_root_element_at_load():
    code = (
        SETUP
        + """
        localStorage.setItem("cl.theme", "dark");
        const dark = load().theme;
        localStorage.setItem("cl.theme", "light");
        return [dark, load().theme];
        """
    )
    assert dom_run(MODULE, code, late=True) == ["dark", "light"]


@needs_node
def test_nothing_is_set_when_no_choice_is_saved_or_the_saved_value_is_unknown():
    code = (
        SETUP
        + """
        const none = load();
        localStorage.setItem("cl.theme", "system");
        localStorage.setItem("cl.sidebar", "<b>");
        localStorage.setItem("cl.lang", "fr");
        return [none, load()];
        """
    )
    nothing = {"theme": None, "sidebar": None, "pending": False}
    assert dom_run(MODULE, code, late=True) == [nothing, nothing]


@needs_node
def test_blocked_storage_does_not_throw_and_leaves_the_defaults_alone():
    code = (
        SETUP
        + """
        Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
          getItem: () => { throw new Error("blocked"); },
        } });
        return load();
        """
    )
    assert dom_run(MODULE, code, late=True) == {"theme": None, "sidebar": None, "pending": False}


@needs_node
def test_the_sidebar_is_collapsed_before_the_first_paint_when_chosen_or_the_window_is_narrow():
    code = (
        SETUP
        + """
        localStorage.setItem("cl.sidebar", "collapsed");
        const chosen = load().sidebar;
        localStorage.setItem("cl.sidebar", "expanded");
        const wide = load().sidebar;
        browser.wide = false;
        return [chosen, wide, load().sidebar];
        """
    )
    assert dom_run(MODULE, code, late=True) == ["collapsed", None, "collapsed"]
    css = read_static("css", "shell.css")
    assert '[data-sidebar="collapsed"] .shell:not([data-collapsed])' in css  # before sidebar.js runs
    page = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert '<div class="shell" id="shell">' in page


@needs_node
def test_the_page_waits_hidden_only_when_the_scripts_will_switch_it_to_another_language():
    code = (
        SETUP
        + """
        const same = load().pending;
        localStorage.setItem("cl.lang", "pt");
        const saved = load().pending;
        localStorage.removeItem("cl.lang");
        browser.languages = ["pt-BR", "en"];
        const browserPt = load().pending;
        root.dataset.defaultLang = "pt";
        return [same, saved, browserPt, load().pending];
        """
    )
    assert dom_run(MODULE, code, late=True) == [False, True, True, False]
    css = read_static("css", "shell.css")
    assert "[data-lang-pending] body { visibility: hidden; animation: show-page 0s 2s forwards; }" in css
