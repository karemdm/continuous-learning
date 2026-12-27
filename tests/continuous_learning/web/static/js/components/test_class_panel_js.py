# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "class-panel.js")

PANEL = """
globalThis.getComputedStyle = (node) => node.style;
["#e6194b", "#3cb44b", "#4363d8"].forEach((color, n) => document.documentElement.style.setProperty(`--class-${n + 1}`, color));
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method ?? "GET", String(url), init.body ? JSON.parse(init.body) : null]);
  const data = String(url).endsWith("/summary") ? { per_class: { c1: 2 }, total_images: 2 } : { id: "c1", name: "cat", color: "#ff0000", description: "x" };
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const mount = (type) => {
  const root = document.createElement("div");
  document.body.append(root);
  mod.mountClassPanel(root, { id: "p1", type, classes: [{ id: "c1", name: "cat", color: "#ff0000" }] });
  return root;
};
const closeDialog = () => document.querySelectorAll("dialog").at(-1).querySelector(".dialog-head .btn").click();
"""


@needs_node
def test_both_places_that_choose_a_class_colour_use_the_one_dialog():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const root = mount("classification");
        const opened = [];
        root.querySelector(".class-color-pick").click();
        opened.push(document.querySelectorAll("dialog").at(-1).querySelector(".color-dialog") !== null);
        closeDialog();
        await tick();
        root.querySelector(".class-list .class-color").click();
        opened.push(document.querySelectorAll("dialog").at(-1).querySelector(".color-dialog") !== null);
        return opened;
        """,
    )
    assert shown == [True, True]  # the new-class form and Settings > classes


@needs_node
def test_a_class_of_the_panel_is_described_through_its_own_address():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const root = mount("detection");
        root.querySelector('.class-list [aria-label="ui.class.describe"]').click();
        document.querySelector("#class-description").value = "a pet";
        document.querySelectorAll("dialog").at(-1).querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        return requests.filter(([method]) => method === "PATCH");
        """,
    )
    assert shown == [["PATCH", "/api/projects/p1/types/detection/classes/c1", {"description": "a pet"}]]


@needs_node
def test_an_anomaly_project_has_its_own_intro_that_says_normal_is_built_in():
    shown = dom_run(MODULE, PANEL + """return mount("anomaly").querySelector(".prose").textContent;""")
    assert shown == "ui.project.classes.intro_anomaly"


@needs_node
def test_the_classes_of_boxes_have_their_own_intro():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        return ["detection", "classification"].map((type) => mount(type).querySelector(".prose").textContent);
        """,
    )
    assert shown == ["ui.project.classes.intro_boxes", "ui.project.classes.intro"]
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "normal" not in words["ui.project.classes.intro_boxes"]


@needs_node
def test_a_multi_label_project_needs_no_normal_or_other_class():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const root = document.createElement("div");
        document.body.append(root);
        const typeList = [{ id: "classification", multi_label: true }];
        mod.mountClassPanel(root, { id: "p1", type: "classification", typeList, classes: [] });
        return root.querySelector(".prose").textContent;
        """,
    )
    assert shown == "ui.project.classes.intro_multi"
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "“normal”" in words["ui.project.classes.intro_multi"]  # said as not needed


@needs_node
def test_the_panel_points_to_importing_images_once_it_has_classes_and_the_project_no_image():
    shown = dom_run(
        MODULE,
        PANEL.replace("total_images: 2", "total_images: 0")
        + """
        const root = mount("classification");
        await tick();
        await tick();
        const empty = root.querySelector(".class-next");
        return [empty.hidden, empty.querySelector("a").textContent];
        """,
    )
    assert shown == [False, "ui.class.next_images"]


@needs_node
def test_the_panel_does_not_point_to_importing_when_the_project_has_images():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const root = mount("classification");
        await tick();
        await tick();
        return root.querySelector(".class-next").hidden;
        """,
    )
    assert shown is True


@needs_node
def test_deleting_a_class_says_how_many_images_kept_to_measure_lose_the_label():
    shown = dom_run(
        MODULE,
        PANEL.replace(
            "{ per_class: { c1: 2 }, total_images: 2 }",
            "{ per_class: { c1: 0 }, reference: { per_class: { c1: 3 } }, total_images: 3 }",
        )
        + """
        const root = mount("classification");
        root.querySelector('.class-list [aria-label="ui.class.delete"]').click();
        await tick();
        await tick();
        return document.querySelectorAll("dialog").at(-1).textContent;
        """,
    )
    assert "ui.class.delete_kept" in shown


@needs_node
def test_a_class_in_use_in_detection_counts_and_moves_its_boxes():
    shown = dom_run(
        MODULE,
        PANEL.replace(
            "{ per_class: { c1: 2 }, total_images: 2 }",
            "{ per_class: { c1: 1, c2: 0 }, boxes_per_class: { c1: 4, c2: 0 }, total_images: 2 }",
        ).replace(
            'classes: [{ id: "c1", name: "cat", color: "#ff0000" }]',
            'classes: [{ id: "c1", name: "cat", color: "#ff0000" }, { id: "c2", name: "dog", color: "#00ff00" }]',
        )
        + """
        const root = mount("detection");
        root.querySelector('.class-list [aria-label="ui.class.delete"]').click();
        await tick();
        await tick();
        const dialog = document.querySelectorAll("dialog").at(-1);
        return [dialog.querySelector("p").textContent, [...dialog.querySelectorAll(".btn")].map((b) => b.textContent)];
        """,
    )
    assert shown[0] == "ui.class.in_use_body_boxes"
    assert "ui.class.in_use_move_boxes" in shown[1]


@needs_node
def test_an_empty_class_name_is_refused_in_the_page_with_the_server_text():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const root = mount("classification");
        await tick();
        requests.length = 0;
        const input = root.querySelector("#class-name");
        input.value = "   ";
        root.querySelector("form").dispatchEvent(new Event("submit", { cancelable: true }));
        await tick();
        return [requests.filter(([method]) => method === "POST").length, root.querySelector("#class-name-error").textContent,
          input.getAttribute("aria-invalid"), input.value];
        """,
    )
    assert shown[0] == 0 and shown[1] != ""  # no request; the text of the code, as the server's answer
    assert shown[2:] == ["true", "   "]


@needs_node
def test_the_page_hears_of_the_classes_only_when_they_change():
    shown = dom_run(
        MODULE,
        PANEL
        + """
        const heard = [];
        const root = document.createElement("div");
        document.body.append(root);
        mod.mountClassPanel(root, { id: "p1", type: "classification", classes: [{ id: "c1", name: "cat", color: "#ff0000" }] }, (classes) => heard.push(classes.length));
        await tick();
        await tick();
        const before = heard.length;  // the first draw and the class counts change nothing
        root.querySelector('.class-list [aria-label="ui.class.describe"]').click();
        document.querySelector("#class-description").value = "a pet";
        document.querySelectorAll("dialog").at(-1).querySelector(".dialog-foot .btn-primary").click();
        await tick();
        await tick();
        return [before, heard];
        """,
    )
    assert shown == [0, [1]]
