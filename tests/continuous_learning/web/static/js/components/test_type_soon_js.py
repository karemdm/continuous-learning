# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR


@needs_node
def test_models_and_evaluate_of_a_type_without_models_show_a_calm_notice_with_links_not_an_error():
    shown = dom_run(
        ("components", "type-soon.js"),
        """
        const draw = (page) => {
          const state = mod.drawTypeSoon("p1", page);
          return [state.className, state.querySelector("h2").textContent, [...state.querySelectorAll("a")].map((a) => [a.className, a.href, a.textContent])];
        };
        return { models: draw("models"), evaluate: draw("evaluate")[1], soon: [mod.isTypeSoon({ code: "type_not_available" }), mod.isTypeSoon({ code: "not_found" }), mod.isTypeSoon(null)] };
        """,
    )
    kind, title, links = shown["models"]
    assert kind == "empty type-soon-state" and "notice-danger" not in kind
    assert title == "ui.type_soon.title.models" and shown["evaluate"] == "ui.type_soon.title.evaluate"
    assert links == [
        ["btn btn-primary", "#/p/p1/label", "ui.next.open_label"],
        ["btn-link", "#/p/p1/data", "ui.type_soon.data"],
    ]  # stays in the project: no link to the list of projects
    assert shown["soon"] == [True, False, False]


def test_the_pages_show_the_notice_and_its_words_say_what_already_works():
    # the whole Models and Evaluate pages and the text files: no runtime equivalent in Node
    for page in ("models.js", "evaluate.js"):
        source = read_static("js", "pages", page)
        assert "if (isTypeSoon(error))" in source and 'drawTypeSoon(shown.id, "' in source
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert {"ui.type_soon.text", "ui.next.open_label", "ui.type_soon.data"} <= set(texts)
        assert {"ui.type_soon.title.models", "ui.type_soon.title.evaluate"} <= set(texts)
        said = " ".join(value for key, value in texts.items() if key.startswith("ui.type_soon.")).lower()
        assert not {"future", "release", "versão", "futura", "yet", "ainda", "boxes", "caixas"} & set(
            said.replace(".", " ").split()
        )
