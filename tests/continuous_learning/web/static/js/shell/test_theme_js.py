from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "theme.js")

PAGE = """
const root = document.documentElement;
const events = [];
document.addEventListener("cl:theme", (event) => events.push(event.detail.theme));
"""


@needs_node
def test_the_choices_cycle_from_system_to_light_to_dark():
    seen = dom_run(MODULE, "return mod.THEMES;")
    assert seen == ["system", "light", "dark"]


@needs_node
def test_without_a_choice_the_theme_is_system():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const plain = mod.currentTheme();
root.dataset.theme = "pink";
return { plain, odd: mod.currentTheme() };
""",
    )
    assert seen == {"plain": "system", "odd": "system"}


@needs_node
def test_light_and_dark_are_set_on_the_page_saved_and_announced():
    seen = dom_run(
        MODULE,
        PAGE
        + """
mod.applyTheme("dark");
const kept = localStorage.getItem("cl.theme");
const dark = { attribute: root.getAttribute("data-theme"), now: mod.currentTheme(), stored: kept };
mod.applyTheme("light");
return { dark, light: root.getAttribute("data-theme"), stored: localStorage.getItem("cl.theme"), events };
""",
    )
    assert seen["dark"] == {"attribute": "dark", "now": "dark", "stored": "dark"}
    assert seen["light"] == "light"
    assert seen["stored"] == "light"
    assert seen["events"] == ["dark", "light"]


@needs_node
def test_system_and_anything_else_leave_the_attribute_unset():
    seen = dom_run(
        MODULE,
        PAGE
        + """
mod.applyTheme("dark");
mod.applyTheme("system");
const system = { has: root.hasAttribute("data-theme"), stored: localStorage.getItem("cl.theme") };
mod.applyTheme("dark");
mod.applyTheme("neon");
return { system, has: root.hasAttribute("data-theme"), stored: localStorage.getItem("cl.theme"), events };
""",
    )
    assert seen["system"] == {"has": False, "stored": "system"}
    assert seen["has"] is False
    assert seen["stored"] == "system"
    assert seen["events"] == ["dark", "system", "dark", "system"]


@needs_node
def test_the_saved_choice_is_applied_at_start_without_an_event():
    seen = dom_run(
        MODULE,
        PAGE
        + """
localStorage.setItem("cl.theme", "dark");
mod.initTheme();
const dark = root.getAttribute("data-theme");
localStorage.setItem("cl.theme", "system");
mod.initTheme();
const system = root.hasAttribute("data-theme");
localStorage.setItem("cl.theme", "garbage");
root.dataset.theme = "light";
mod.initTheme();
return { dark, system, garbage: root.hasAttribute("data-theme"), events };
""",
    )
    assert seen == {"dark": "dark", "system": False, "garbage": False, "events": []}
