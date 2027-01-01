# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

MODULE = ("components", "goal-status.js")


@needs_node
def test_the_anomaly_line_counts_normal_images_against_what_the_suggestions_need():
    short, enough = node_json(MODULE, "normalText", "[normalText(2), normalText(7)]")
    assert short == "ui.goal.anomaly.short" and enough == "ui.goal.anomaly.enough"


@needs_node
def test_the_anomaly_type_never_says_that_classes_are_under_the_goal():
    shown = dom_run(
        MODULE,
        """
        globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => (String(url).endsWith("/goal") ? { per_class: 5 } : { per_class: { n: 40, d1: 40, d2: 40 }, teaching_per_class: { n: 7, d1: 1, d2: 0 } }) });
        const line = async (type) => {
          const made = mod.createGoalLine({ id: "p1", type, classes: [{ id: "n", reserved: true }, { id: "d1" }, { id: "d2" }] });
          await made.refresh();
          return [made.element.hidden, made.element.textContent];
        };
        return [await line("anomaly"), await line("classification")];
        """,
    )
    # seven Normal images reach the goal; the two defect classes under it are not counted
    assert shown == [[False, "ui.goal.anomaly.enough"], [False, "ui.goal.under ui.goal.field"]]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.goal.anomaly.short", "ui.goal.anomaly.enough"):
            assert "{minimum}" in texts[f"{key}.other"] or key.endswith("enough")
            assert "Normal" in texts[f"{key}.one"] and "{shown}" in texts[f"{key}.other"]


@needs_node
def test_the_goal_sentences_name_the_unit_of_the_goal_in_both_languages():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.goal.under.one", "ui.goal.under.other", "ui.goal.met"):
            assert "{shown}" in texts[key] and "{goal:" in texts[key]


@needs_node
def test_the_line_names_the_classes_under_the_goal_and_links_to_where_the_goal_is_set():
    book = {key: texts("en")[key] for key in ("ui.goal.under.other", "ui.goal.more", "ui.goal.field")}
    shown = dom_run(
        MODULE,
        "const book = "
        + json.dumps(book)
        + """;
        const counts = { a: 9, b: 1, c: 0, d: 2, e: 3, gone: 0 };
        globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => (String(url).includes("i18n") ? book : String(url).endsWith("/goal") ? { per_class: 5 } : { per_class: { a: 99, b: 99, c: 99, d: 99, e: 99 }, teaching_per_class: counts }) });
        await (await import("""
        + I18N_URL
        + """)).setLanguage("en", false);
        const classes = ["a", "b", "c", "d", "e"].map((id) => ({ id, name: id.toUpperCase() }));
        const made = mod.createGoalLine({ id: "p1", type: "classification", classes });
        await made.refresh();
        const link = made.element.querySelector("a");
        return [made.element.textContent, link.getAttribute("href")];
        """,
    )
    # what learning uses decides, not the images accepted in a batch (per_class says 99); the order is the project's
    # three are named and the rest counted (a class gone shows its id)
    assert shown == [
        "5 classes have fewer than 5 images to learn from: B, C, D, and 2 more. Goal per class",
        "#/p/p1/overview",
    ]


@needs_node
def test_with_no_image_left_to_label_the_line_says_where_more_examples_come_from():
    shown = dom_run(
        MODULE,
        """
        const line = async (summary) => {
          document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
          globalThis.fetch = async (url) => ({ ok: true, status: 200, headers: new Headers(),
            json: async () => (String(url).endsWith("/goal") ? { per_class: 10 } : { per_class: { a: 7 }, teaching_per_class: { a: 7 }, ...summary }) });
          const made = mod.createGoalLine({ id: "p1", type: "classification", classes: [{ id: "a" }] });
          await made.refresh();
          return made.element.textContent;
        };
        return [
          await line({ total_images: 20, labeled: 7, reference: { total: 13 } }),
          await line({ total_images: 7, labeled: 7, reference: { total: 0 } }),
          await line({ total_images: 30, labeled: 7, reference: { total: 13 } }),
        ];
        """,
    )
    assert shown == [
        "ui.goal.under ui.goal.none_left_kept ui.goal.field",
        "ui.goal.under ui.goal.none_left ui.goal.field",
        "ui.goal.under ui.goal.field",
    ]
