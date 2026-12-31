# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "project-types.js")


@needs_node
def test_settings_lists_the_types_with_change_type_and_offers_the_ones_that_can_be_added():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        host.hidden = true;
        const asked = [];
        const project = { type: "classification", typeList: [{ id: "classification", classes: [{}, {}], labeled: 3 }] };
        const catalogue = [{ id: "classification" }, { id: "detection" }, { id: "segmentation" }];  // the answer of GET /api/types
        mod.drawTypes(host, { project, images: 6, catalogue, onAdd: (type) => asked.push(["add", type]), onChange: (type) => asked.push(["change", type]) });
        host.querySelector(".type-change").click();
        const add = host.querySelector(".type-offer button");
        add.click();
        const busy = add.disabled;
        await new Promise((resolve) => setTimeout(resolve, 0));
        const rows = host.querySelectorAll("tbody tr").map((row) => row.querySelector("th span").textContent);
        const offers = host.querySelectorAll(".type-offer-name").map((name) => name.textContent);
        return [host.hidden, rows, offers, asked, [busy, add.disabled], host.querySelectorAll("thead th").length];
        """,
    )
    hidden, rows, offers, asked, disabled, columns = shown
    assert hidden is False and rows == ["ui.type.classification.chip"]
    assert offers == ["ui.type.detection.chip", "ui.type.segmentation.chip"]
    assert ["change", "classification"] in asked and ["add", "detection"] in asked
    assert disabled == [True, False] and columns == 5  # a double click does not add it twice


@needs_node
def test_settings_lets_classification_choose_several_classes_per_image_only_while_it_holds_no_work():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        const asked = [];
        const draw = (changeable) => {
          const typeList = [{ id: "classification", classes: [], labeled: 0, changeable, multi_label: false }, { id: "detection", classes: [], labeled: 0 }];
          mod.drawTypes(host, { project: { type: "classification", typeList }, images: 6, catalogue: [], onAdd: () => {}, onChange: () => {}, onMultiLabel: (value) => asked.push(value) });
          return host.querySelectorAll(".type-multi-input");
        };
        const free = draw(true);
        free[0].checked = true;
        free[0].dispatchEvent(new Event("change"));
        const locked = draw(false);
        return [free.length, asked, locked[0].disabled, host.querySelector(".type-multi-locked")?.textContent ?? null];
        """,
    )
    count, asked, disabled, title = shown
    assert count == 1 and asked == [True]  # only the classification type has the choice
    assert disabled is True and title == "ui.project.multi_label.locked"  # a locked choice says why, under it


@needs_node
def test_settings_offers_change_type_only_for_a_type_that_holds_no_work():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        const typeList = [{ id: "classification", classes: [{}], labeled: 3, changeable: false }, { id: "detection", classes: [], labeled: 0, changeable: true }];
        mod.drawTypes(host, { project: { type: "classification", typeList }, images: 6, catalogue: [], onAdd: () => {}, onChange: () => {} });
        return host.querySelectorAll("tbody tr").map((row) => {
          const locked = row.querySelector(".type-locked");
          return [Boolean(row.querySelector(".type-change")), locked ? [locked.disabled, locked.className, row.querySelector(`#${locked.getAttribute("aria-describedby")}`).textContent === locked.title] : null];
        });
        """,
    )
    # a locked type shows the same button as the others, off, and says why
    assert shown == [
        [False, [True, "btn btn-secondary btn-sm type-locked", True]],
        [True, None],
    ]


@needs_node
def test_settings_says_the_labeled_images_in_the_words_of_the_other_screens():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        const project = { type: "classification", typeList: [{ id: "classification", classes: [{}], labeled: 30, references: 30 }] };
        mod.drawTypes(host, { project, images: 60, catalogue: [], onAdd: () => {}, onChange: () => {} });
        const cell = host.querySelectorAll("tbody td")[1];
        return [cell.textContent, cell.getAttribute("title")];
        """,
    )
    # "30 of 30 (100%)" on one line, "30 of 30 labeled (100%) · 30 kept to measure" as its tooltip
    assert shown == ["ui.projects.labeled_cell", "ui.label.progress.text · ui.data.count.references"]


@needs_node
def test_settings_keeps_the_types_of_the_project_apart_from_the_types_it_can_add():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        const project = { type: "classification", typeList: [{ id: "classification", classes: [], labeled: 0 }] };
        const draw = (catalogue) => {
          mod.drawTypes(host, { project, images: 0, catalogue, onAdd() {}, onChange() {} });
          return [host.querySelectorAll("h3").map((title) => title.textContent), host.querySelectorAll("ul.type-offers").length];
        };
        return [draw([{ id: "detection", available: true }]), draw([{ id: "classification", available: true }])];
        """,
    )
    # the table sits under the title of the section; only the types to add have a heading of their own
    assert shown == [[["ui.project.types.can_add"], 1], [[], 0]]
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.project.types.own"] != words["ui.project.types.can_add"]


@needs_node
def test_each_type_counts_out_of_its_own_images_kept_to_measure():
    shown = dom_run(
        MODULE,
        """
        const host = document.createElement("section");
        const typeList = [{ id: "classification", classes: [{}], labeled: 30, references: 6 }, { id: "detection", classes: [], labeled: 0, references: 0 }];
        mod.drawTypes(host, { project: { type: "classification", typeList }, images: 36, catalogue: [], onAdd: () => {}, onChange: () => {} });
        const bar = (row) => row.querySelector("[role=progressbar]").getAttribute("aria-valuemax");
        return host.querySelectorAll("tbody tr").map((row) => [row.querySelectorAll("td")[1].textContent, bar(row)]);
        """,
    )
    assert shown == [
        ["ui.projects.labeled_cell", "30"],
        ["ui.projects.labeled_cell", "36"],
    ]  # Detection: 0 of 36, not 0 of 30
