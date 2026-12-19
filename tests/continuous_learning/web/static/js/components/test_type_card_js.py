# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

CHANGE_TYPE_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "change-type-dialog.js").as_uri())


@needs_node
def test_a_type_card_has_an_icon_and_the_name_of_the_badge_over_its_sentence():
    shown = dom_run(
        ("components", "type-card.js"),
        """
        const input = document.createElement("input");
        const card = mod.typeCard({ id: "detection", input, titleId: "t-detection" });
        const soon = mod.typeCard({ id: "anomaly", input: document.createElement("input"), titleId: "t-anomaly", soon: true });
        const mark = card.querySelector(".type-icon");
        return [card.localName, card.className, mark.getAttribute("aria-hidden"), mark.children.length > 0,
          card.querySelector("strong").id, card.querySelector("strong").textContent, card.querySelector(".type-text .muted").textContent,
          card.lastChild === input, soon.className, soon.querySelector(".type-soon").textContent, input.getAttribute("aria-label")];
        """,
    )
    assert shown == [
        "label",
        "type-card",
        "true",
        True,
        "t-detection",
        "ui.type.detection.chip",
        "ui.type.detection.hint",
        True,
        "type-card is-soon",
        "ui.type.soon",
        "ui.type.detection.chip",
    ]


@needs_node
def test_change_type_offers_each_type_the_project_lacks_as_a_card():
    shown = dom_run(
        ("components", "type-card.js"),
        """
        globalThis.fetch = async (url) => {
          const types = String(url).endsWith("/api/types")
            ? [{ id: "classification" }, { id: "detection" }, { id: "anomaly" }]
            : [{ id: "classification" }];
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ types }) };
        };
        const { changeTypeDialog } = await import("""
        + CHANGE_TYPE_URL
        + """);
        await changeTypeDialog({ id: "p1" }, "classification", () => {});
        const dialog = document.querySelector("dialog");
        return [...dialog.querySelectorAll(".type-card")].map((card) => [card.dataset.type, card.querySelector("strong").id, card.querySelector("input").type]);
        """,
    )
    assert shown == [
        ["detection", "ct-type-detection-title", "radio"],
        ["anomaly", "ct-type-anomaly-title", "radio"],
    ]


def test_a_type_card_is_marked_by_its_border_and_every_type_has_its_words():
    # the New project dialog, the stylesheet and the text files: no runtime equivalent in Node
    assert "typeCard({ id: item.id" in read_static("js", "components", "project-dialogs.js")
    css = read_static("css", "projects.css")
    assert ".type-card:has(input:checked) { border-color: var(--brand);" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for kind in ("classification", "detection", "segmentation", "anomaly"):
            assert texts[f"ui.type.{kind}.chip"] and texts[f"ui.type.{kind}.hint"]
