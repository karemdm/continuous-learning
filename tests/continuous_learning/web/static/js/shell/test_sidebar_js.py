# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_label_css, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("shell", "sidebar.js")
I18N_URL = json.dumps((STATIC_DIR / "js" / "shell" / "i18n.js").as_uri())

# the page the module reads when it loads (the ids of templates/base.html), and a window whose size the test sets
SETUP = """
const make = (tag, id, parent, attributes = {}) => {
  const node = document.createElement(tag);
  if (id) node.setAttribute("id", id);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  parent.append(node);
  return node;
};
const shell = make("div", "shell", document.body);
const sidebar = make("aside", "sidebar", shell);
make("a", null, sidebar, { class: "brand" });
const switcher = make("button", "project-switcher", sidebar, { class: "project-switcher" });
make("span", "switcher-name", switcher);
make("span", "project-dot", switcher);
const toggle = make("button", "sidebar-toggle", sidebar);
make("span", null, toggle, { "data-i18n": "ui.nav.collapse" });
const scrim = make("div", "scrim", shell);
for (const id of ["nav-project", "project-menu", "project-menu-list", "more-panel"]) make("div", id, shell);
make("input", "project-search", shell);
make("div", "project-switch", shell);
make("div", "bottom-more", shell);
make("button", "more-button", shell);
const widths = { wide: false, phone: false };
const media = [];
globalThis.matchMedia = (query) => {
  const list = { query, addEventListener: (type, fn) => media.push(fn) };
  Object.defineProperty(list, "matches", { get: () => (query.includes("min-width") ? widths.wide : widths.phone) });
  return list;
};
const windowHandlers = {};
globalThis.addEventListener = (type, fn) => { windowHandlers[type] = fn; };
const mod = await load();
const state = () => ({ collapsed: shell.dataset.collapsed, peek: shell.dataset.peek, scrim: scrim.hidden, inert: sidebar.inert });
"""


@needs_node
def test_a_button_with_visible_words_is_named_with_them():
    """WCAG 2.5.3: the project switcher is named from what it shows (the project name leads its name)."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const texts = { "ui.nav.switch_project_named": "{name}: change project", "ui.nav.switch_project": "Change project" };
        globalThis.fetch = async () => ({ ok: true, json: async () => texts });
        await (await import("""
        + I18N_URL
        + """)).setLanguage("en", false);
        mod.initSidebar();
        const label = () => switcher.getAttribute("aria-label");
        const before = label();
        mod.updateSidebar({ kind: "project", projectId: "p0001", section: "overview", name: "Birds" });
        return { before, named: label(), shown: document.getElementById("switcher-name").textContent };
        """,
        late=True,
    )
    assert shown["before"] == "Change project"
    assert shown["named"] == "Birds: change project" and shown["shown"] == "Birds"


def test_the_task_button_and_the_project_switcher_are_named_in_every_language(client):
    summary = read_static("js", "components", "project-summary.js")
    assert '"aria-label": t("ui.tasks.show_named", { name: task.name })' in summary
    assert "data-i18n-aria-label" not in client.get("/").text.split('id="project-switcher"')[1].split(">")[0]
    en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert en["ui.tasks.show_named"].replace(" of {name}", "") == en["ui.tasks.show"]
    assert en["ui.nav.switch_project_named"].startswith("{name}")


@needs_node
def test_a_phone_has_the_bottom_bar_and_no_drawer_that_repeats_it():
    """The sidebar is out of reach on a phone (the bottom bar has every place) and its toggle opens no drawer."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.initSidebar();
        const medium = state();
        widths.phone = true;
        media.forEach((fn) => fn());
        toggle.click();
        return { medium, phone: state() };
        """,
        late=True,
    )
    assert shown["medium"]["inert"] is False
    assert shown["phone"]["inert"] is True
    assert "open-drawer" not in (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert ".sidebar { display: none; }" in read_static("css", "shell.css")


@needs_node
def test_every_section_keeps_the_sidebar_the_person_chose_and_label_has_a_page_title_like_the_others():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        widths.wide = true;
        mod.initSidebar();
        const seen = {};
        for (const section of ["overview", "label", "data"]) {
          mod.updateSidebar({ kind: "project", projectId: "p0001", section, name: "Birds" });
          seen[section] = shell.dataset.collapsed;
        }
        toggle.click();
        mod.updateSidebar({ kind: "project", projectId: "p0001", section: "label", name: "Birds" });
        const chosen = shell.dataset.collapsed;
        mod.updateSidebar({ kind: "project", projectId: "p0001", section: "data", name: "Birds" });
        return { seen, chosen, other: shell.dataset.collapsed };
        """,
        late=True,
    )
    assert shown["seen"] == {"overview": "false", "label": "false", "data": "false"}
    assert shown["chosen"] == "true" and shown["other"] == "true"  # the choice follows the person into Label
    css = read_label_css()
    head = css[css.index(".label-head .area-title") :].splitlines()[0]
    assert "var(--text-xl)" in head and "label-project" not in css
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert "label-project" not in page


@needs_node
def test_a_resize_that_changes_the_layout_closes_the_peek():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        mod.initSidebar();
        toggle.click();
        const open = state();
        windowHandlers.resize();
        const same = state();
        widths.wide = true;
        windowHandlers.resize();
        return { open, same, changed: state() };
        """,
        late=True,
    )
    assert shown["open"]["peek"] == "true" and shown["open"]["scrim"] is False
    assert shown["same"]["peek"] == "true"  # a resize that keeps the layout leaves the peek
    assert shown["changed"]["peek"] == "false" and shown["changed"]["scrim"] is True
