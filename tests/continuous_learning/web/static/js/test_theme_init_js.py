import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("theme-init.js",)
SCRIPT_URL = json.dumps(STATIC_DIR.joinpath("js", "theme-init.js").as_uri())

SETUP = f"""
const {{ createRequire }} = await import("node:module");
const {{ fileURLToPath }} = await import("node:url");
const file = fileURLToPath({SCRIPT_URL});
const require = createRequire(file);
const load = () => {{
  delete require.cache[file];  // the script runs again at every load, as on every page
  require(file);
}};
const theme = () => document.documentElement.dataset.theme ?? null;
"""


@needs_node
def test_a_saved_dark_or_light_choice_is_set_on_the_root_element_at_load():
    code = (
        SETUP
        + """
        localStorage.setItem("cl.theme", "dark");
        load();
        const dark = theme();
        localStorage.setItem("cl.theme", "light");
        load();
        return [dark, theme()];
        """
    )
    assert dom_run(MODULE, code) == ["dark", "light"]


@needs_node
def test_nothing_is_set_when_no_choice_is_saved_or_the_saved_value_is_unknown():
    code = (
        SETUP
        + """
        load();
        const none = theme();
        localStorage.setItem("cl.theme", "system");
        load();
        const unknown = theme();
        localStorage.setItem("cl.theme", "<b>");
        load();
        return [none, unknown, theme()];
        """
    )
    assert dom_run(MODULE, code) == [None, None, None]


@needs_node
def test_blocked_storage_does_not_throw_and_leaves_the_system_theme_alone():
    code = (
        SETUP
        + """
        Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
          getItem: () => { throw new Error("blocked"); },
        } });
        load();
        return theme();
        """
    )
    assert dom_run(MODULE, code) is None
