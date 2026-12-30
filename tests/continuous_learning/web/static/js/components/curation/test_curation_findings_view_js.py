import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

from continuous_learning.core.errors import texts

I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())


@needs_node
def test_the_empty_selection_points_to_the_check_in_curation_and_to_the_map_in_map():
    # Curation lost the map: its empty line names the check above;
    # with the clusters hidden the line of Map never names a cluster
    code = "[[false, true], [true, true], [true, false]].map(([m, c]) => emptyKey(m, c))"
    keys = node_json(("components", "curation", "curation-findings-view.js"), "emptyKey", code)
    assert keys[:2] == ["ui.curation.nothing_selected", "ui.curation.nothing_selected_plain"]
    for lang in ("pt", "en"):
        assert "map" not in texts(lang)[keys[0]].lower()  # "mapa" in pt
        assert "cluster" not in texts(lang)[keys[2]].lower()
    assert texts("en")[keys[1]] == "Nothing selected. Pick a cluster or draw on the map."


@needs_node
def test_the_health_chip_of_an_image_comes_from_the_tiles_the_server_flagged():
    shown = dom_run(
        ("components", "curation", "curation-findings-view.js"),
        """
        const s = { parts: { findings: null, labelCheck: null }, flagged: { x: ["odd", "blurry"] } };
        const cell = document.createElement("div");
        mod.decorateFinding(s, cell, { id: "x" });
        const other = document.createElement("div");
        mod.decorateFinding(s, other, { id: "y" });
        return { more: cell.querySelector(".cur-finding-more").textContent,
                 title: cell.querySelector(".cur-finding").getAttribute("title"),
                 none: other.children.length };
        """,
    )
    assert shown["more"] == "+1" and shown["none"] == 0
    assert shown["title"].count(",") == 1  # one chip per tile, read without the findings of the scope


@needs_node
def test_the_chips_of_the_grid_are_written_again_in_the_new_language():
    books = {
        lang: {"ui.curation.check.blurry": texts(lang)["ui.curation.check.blurry"]} for lang in ("en", "pt")
    }
    shown = dom_run(
        ("components", "curation", "curation-findings-view.js"),
        "const books = "
        + json.dumps(books)
        + """;
        globalThis.fetch = async (url) => ({ ok: true, status: 200,
          json: async () => books[String(url).includes("pt") ? "pt" : "en"] });
        const i18n = await import("""
        + I18N_URL
        + """);
        await i18n.setLanguage("pt", false);
        const cell = document.createElement("div");
        cell.setAttribute("data-index", "0");
        const grid = { element: document.createElement("div"), imageAt: () => ({ id: "x" }) };
        grid.element.append(cell);
        const s = { parts: { findings: null, labelCheck: null }, flagged: { x: ["blurry"] }, grid };
        mod.decorateFinding(s, cell, { id: "x" });
        const before = cell.querySelector(".cur-finding-name").textContent;
        await i18n.setLanguage("en", false);
        mod.redecorateFindings(s);
        return [before, cell.querySelector(".cur-finding-name").textContent,
                cell.querySelectorAll(".cur-finding").length];
        """,
    )
    assert shown == [texts("pt")["ui.curation.check.blurry"], texts("en")["ui.curation.check.blurry"], 1]


@needs_node
def test_the_chips_come_from_the_flags_of_the_images_shown_leak_first_then_the_mislabel():
    shown = dom_run(
        ("components", "curation", "curation-findings-view.js"),
        """
        const groupFlags = { x: ["leak", "duplicate"] };
        const checkFlags = { x: { id: "c2", name: "dog" } };
        const s = { parts: { labelCheck: null }, flagged: { x: ["blurry"] }, groupFlags, checkFlags };
        const cell = document.createElement("div");
        mod.decorateFinding(s, cell, { id: "x" });
        const name = cell.querySelector(".cur-finding-name").textContent;
        return [name, cell.querySelector(".cur-finding").title];
        """,
    )
    assert shown[0] == "ui.curation.finding.leak"
    assert shown[1].split(", ") == [
        "ui.curation.finding.leak",
        "ui.curation.finding.duplicate",
        "ui.curation.finding.mislabel",
        "ui.curation.check.blurry",
    ]
