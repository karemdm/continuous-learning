# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "label", "label-info.js")

FACTS = """
const facts = (extra) => ({ name: "a.jpg", size: "10 x 10", position: "1 of 2", item: null, how: "", hasReference: false, ...extra });
"""


@needs_node
def test_the_info_of_an_anomaly_suggestion_says_what_it_looks_like_and_why():
    shown = dom_run(
        MODULE,
        FACTS
        + """
        const info = mod.createLabelInfo();
        const why = (reserved, level) => {
          info.update(facts({ suggestion: { item: { id: "c", name: "C", color: "#f00", reserved }, level, anomaly: true, model: 2, near: [] } }));
          return info.element.querySelector(".looks-like-why").textContent;
        };
        return [why(true, "likely"), why(true, "uncertain"), why(false, "likely"), why(false, "dont_know")];
        """,
    )
    assert shown == [
        "ui.learn.why.normal_likely",
        "ui.learn.why.normal_uncertain",
        "ui.learn.why.abnormal_likely",
        "ui.learn.why.abnormal_uncertain",
    ]
    texts_en = (STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8")
    for side in ("normal", "abnormal"):
        for level in ("likely", "uncertain"):
            assert f'"ui.learn.why.{side}_{level}"' in texts_en


@needs_node
def test_the_info_names_the_folder_of_the_file_only_when_it_has_one():
    shown = dom_run(
        MODULE,
        FACTS
        + """
        const info = mod.createLabelInfo();
        const terms = (image) => {
          info.update(facts({ image }));
          return [...info.element.querySelectorAll("dt")].map((term) => term.textContent).slice(0, 3);
        };
        return [terms({ id: "a", folder: "day1" }), terms({ id: "b", folder: "" })];
        """,
    )
    assert shown[0] == ["ui.label.info.file", "ui.label.info.folder", "ui.label.info.size"]
    assert shown[1] == ["ui.label.info.file", "ui.label.info.size", "ui.label.info.position"]


@needs_node
def test_the_info_of_a_defect_label_says_it_only_measures_the_model():
    shown = dom_run(
        MODULE,
        FACTS
        + """
        const info = mod.createLabelInfo();
        const rows = (measureOnly) => {
          info.update(facts({ measureOnly }));
          return [...info.element.querySelectorAll("dd")].map((row) => row.textContent);
        };
        return { defect: rows(true), normal: rows(false) };
        """,
    )
    assert "ui.label.info.measure_only" in shown["defect"]
    assert "ui.label.info.measure_only" not in shown["normal"]


@needs_node
def test_the_info_tells_the_flag_and_the_notes_which_image_is_on_screen_and_says_when_it_was_checked():
    shown = dom_run(
        MODULE,
        FACTS
        + """
        const told = [];
        const flag = { element: document.createElement("section"), show: (image) => told.push(["flag", image?.id ?? null]) };
        const notes = { show: (image) => told.push(["notes", image?.id ?? null]) };
        const info = mod.createLabelInfo({ flag, notes });
        info.update(facts({ image: { id: "i1", checked_at: "2026-12-01T10:00:00Z" } }));
        const terms = info.element.querySelectorAll("dt").map((dt) => dt.textContent);
        info.update(null);
        return { told, checked: terms.includes("ui.flags.info_checked") };
        """,
    )
    assert shown["told"] == [["flag", "i1"], ["notes", "i1"], ["flag", None], ["notes", None]]
    assert shown["checked"] is True
