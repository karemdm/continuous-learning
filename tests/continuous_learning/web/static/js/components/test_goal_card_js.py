# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "goal-card.js")
PROJECT_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())

SETUP = (
    """
const projects = await import("""
    + PROJECT_URL
    + """);
projects.setCurrentProject({ id: "p1", name: "P" });
const classes = [{ id: "a", name: "A", color: "#ff0000" }, { id: "b", name: "B", color: "#00ff00" }];
const draw = (unlabeled) => {
  const host = document.createElement("section");
  mod.drawGoalCard(host, { project: { id: "p1", type: "classification" }, classes, counts: { a: 5, b: 2 }, goal: 5, pace: null, unlabeled });
  return host;
};
const links = (host) => host.querySelectorAll(".goal-list .btn").map((link) => [link.localName, link.textContent, link.getAttribute("href")]);
"""
)


@needs_node
def test_the_anomaly_goal_counts_the_normal_images_and_lists_the_defects_without_a_goal():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const host = document.createElement("section");
        const both = [{ id: "n", name: "Normal", color: "#00ff00", reserved: true }, { id: "d", name: "Defect", color: "#ff0000" }];
        mod.drawGoalCard(host, { project: { id: "p1", type: "anomaly" }, classes: both, counts: { n: 10, d: 4 }, goal: 10, pace: null, unlabeled: 0 });
        const defect = host.querySelector(".goal-defect");
        return [host.querySelectorAll(".goal-list .goal-row").length, host.querySelectorAll(".goal-list .goal-name-text")[0].textContent,
          defect.querySelector(".goal-name-text").textContent, defect.querySelector(".goal-count").textContent, defect.querySelector(".goal-note").textContent,
          host.querySelector(".goal-project"), defect.querySelectorAll("[role=progressbar]").length];
        """,
    )
    assert shown == [
        2,
        "Normal",
        "Defect",
        "ui.goal.labeled",
        "ui.goal.no_goal",
        None,
        0,
    ]  # no row of the whole project: it would repeat Normal


@needs_node
def test_a_class_over_its_goal_says_its_images_and_the_goal_not_a_count_of_more_than_all():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const host = document.createElement("section");
        mod.drawGoalCard(host, { project: { id: "p1", type: "classification" }, classes, counts: { a: 7, b: 2 }, goal: 5, pace: null, unlabeled: 3 });
        return [...host.querySelectorAll(".goal-list .goal-count")].map((cell) => cell.textContent);
        """,
    )
    assert shown == ["ui.goal.over", "ui.goal.of"]


@needs_node
def test_the_progress_card_says_what_it_counts_and_what_the_goal_sets():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const host = draw(3);
        return [host.querySelector(".goal-hint").textContent, host.querySelector(".goal-project .goal-count").textContent];
        """,
    )
    assert shown == ["ui.goal.hint", "ui.goal.of"]
    for language, words, unit in (
        ("en", ("once for each class", "never changes learning"), "{goal:image|images}"),
        ("pt", ("uma vez para cada classe", "nunca muda o aprendizado"), "{goal:imagem|imagens}"),
    ):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        # the long explanation is the tooltip of "Goal per class"
        assert all(word in texts["ui.goal.field_help"] for word in words)
        assert texts["ui.goal.of"].endswith(unit)  # "37 of 10" never reads as boxes: the count names its unit


@needs_node
def test_the_progress_card_is_the_one_table_of_the_classes_and_links_to_data_when_nothing_is_left_to_label():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const host = draw(3);
        const manage = host.querySelector(".section-head a");
        return {
          manage: [manage.textContent, manage.getAttribute("href")],
          rows: host.querySelectorAll(".goal-row .goal-name-text").map((name) => name.textContent),
          some: links(host), none: links(draw(0)),
          whole: [host, draw(0)].map((card) => card.querySelectorAll(".goal-project .btn").map((link) => [link.localName, link.textContent, link.getAttribute("href")])),
        };
        """,
    )
    assert shown["manage"] == ["ui.project.manage_classes", "#/p/p1/settings"]
    assert shown["rows"] == ["A", "B"]
    # only the class under the goal links to Label while images are left; when none is, the row of the whole
    # project links to Data once (not one identical link per class)
    assert shown["some"] == [["button", "ui.goal.label_class", None]]
    assert shown["none"] == []
    assert shown["whole"] == [[], [["a", "ui.next.images.action", "#/p/p1/data"]]]


@needs_node
def test_a_single_class_has_no_row_of_the_whole_project_and_links_to_data_itself_when_nothing_is_left():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const alone = (unlabeled) => {
          const host = document.createElement("section");
          mod.drawGoalCard(host, { project: { id: "p1", type: "classification" }, classes: classes.slice(0, 1), counts: { a: 2 }, goal: 5, pace: null, unlabeled });
          return [host.querySelector(".goal-project"), host.querySelectorAll(".goal-row .btn").map((link) => [link.localName, link.getAttribute("href")])];
        };
        return [alone(3), alone(0)];
        """,
    )
    assert shown == [[None, [["button", None]]], [None, [["a", "#/p/p1/data"]]]]


@needs_node
def test_with_images_kept_to_measure_the_missing_note_says_so_and_offers_to_use_them():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const host = document.createElement("section");
        mod.drawGoalCard(host, { project: { id: "p1", type: "classification" }, classes, counts: { a: 5, b: 2 }, goal: 5, pace: null, unlabeled: 0, kept: 28 });
        const whole = host.querySelector(".goal-project");
        return [whole.querySelector(".goal-missing").textContent, whole.querySelector(".btn").textContent];
        """,
    )
    assert shown == ["ui.goal.missing_kept", "ui.goal.use_kept"]


def test_the_project_summary_counts_the_images_left_to_label_for_the_card():
    summary = read_static("js", "components", "project-summary.js")
    assert "const unlabeled = Math.max(0, labelableImages(images, references) - numbers.labeled);" in summary
    assert "if (progress && project.classes.length > 0) {" in summary and "classes.hidden = true;" in summary
