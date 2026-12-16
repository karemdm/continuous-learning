import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_progress_card_says_what_it_counts_and_what_the_goal_sets():
    code = read_static("js", "components", "goal-card.js")
    assert 'el("p", { class: "muted goal-hint", text: t("ui.goal.hint") })' in code
    for language, words in (
        ("en", ("once for each class", "never changes learning")),
        ("pt", ("uma vez para cada classe", "nunca muda o aprendizado")),
    ):
        hint = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))[
            "ui.goal.hint"
        ]
        assert all(word in hint for word in words)


def test_the_progress_card_is_the_one_table_of_the_classes_and_links_to_data_when_nothing_is_left_to_label():
    code = read_static("js", "components", "goal-card.js")
    assert 'href: sectionHref("settings") }, t("ui.project.manage_classes"))' in code
    assert (
        "if (unlabeled === 0) {" in code
        and 'href: sectionHref("data")' in code
        and 't("ui.data.add")' in code
    )
    summary = read_static("js", "components", "project-summary.js")
    assert "const unlabeled = Math.max(0, labelableImages(images, references) - numbers.labeled);" in summary
    assert "if (progress && project.classes.length > 0) {" in summary and "classes.hidden = true;" in summary
