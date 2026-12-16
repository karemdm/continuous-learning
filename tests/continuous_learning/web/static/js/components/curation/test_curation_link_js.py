from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "curation", "curation-link.js")

PAGE = """
globalThis.location = { hash: "" };
let findings = { ready: true, counts: { leaks: 2 } };
let status = 200;
globalThis.fetch = async () => ({
  ok: status === 200, status, json: async () => (status === 200 ? findings : { code: "project_not_found" }),
  headers: new Headers(),
});
const host = document.createElement("div");
"""


@needs_node
def test_the_line_names_the_leaks_and_links_to_curation_in_data():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.mountCurationLink(host, { id: "p1" });
        const link = host.querySelector("a");
        return { hidden: host.hidden, text: host.textContent, href: link.getAttribute("href"),
                 label: link.textContent };
        """,
    )
    assert shown["hidden"] is False
    assert "ui.curation.overview_leaks" in shown["text"]
    assert shown["href"] == "#/p/p1/data"
    assert shown["label"] == "ui.curation.overview_open"


@needs_node
def test_following_the_link_makes_curation_the_tab_of_data_for_that_project():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.mountCurationLink(host, { id: "p1" });
        const before = localStorage.getItem("cl.data_tab_p1");
        host.querySelector("a").click();
        return { before, after: localStorage.getItem("cl.data_tab_p1"),
          other: localStorage.getItem("cl.data_tab_p2") };
        """,
    )
    assert shown == {"before": None, "after": "curation", "other": None}


@needs_node
def test_without_leaks_the_host_is_hidden_and_emptied():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.mountCurationLink(host, { id: "p1" });
        findings = { ready: true, counts: { leaks: 0 } };
        await mod.mountCurationLink(host, { id: "p1" });
        const none = { hidden: host.hidden, children: host.childNodes.length };
        findings = { ready: false };
        await mod.mountCurationLink(host, { id: "p1" });
        return { none, notReady: host.hidden };
        """,
    )
    assert shown["none"] == {"hidden": True, "children": 0}
    assert shown["notReady"] is True


@needs_node
def test_a_failed_read_hides_the_line_instead_of_breaking_the_overview():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        status = 404;
        await mod.mountCurationLink(host, { id: "p1" });
        return { hidden: host.hidden, children: host.childNodes.length };
        """,
    )
    assert shown == {"hidden": True, "children": 0}
