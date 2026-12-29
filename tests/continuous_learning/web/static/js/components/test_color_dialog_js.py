# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.projects import classes
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "color-dialog.js")

PALETTE = """
globalThis.getComputedStyle = (node) => node.style;
["#e6194b", "#3cb44b", "#4363d8"].forEach((color, n) => document.documentElement.style.setProperty(`--class-${n + 1}`, color));
const dialog = () => document.querySelectorAll("dialog").at(-1);
const confirm = async () => { dialog().querySelector(".dialog-foot .btn-primary").click(); await tick(); await tick(); };
"""


@needs_node
def test_the_dialog_offers_the_palette_first_and_the_picker_behind_more_colours():
    shown = dom_run(
        MODULE,
        PALETTE
        + """
        const chosen = mod.chooseColor({ title: "Colour", confirm: "Use", current: null });
        const body = dialog().querySelector(".color-dialog");
        const order = body.children.map((node) => node.className || node.tagName);
        const more = body.querySelector(".color-more");
        const picker = body.querySelector("#color-picker");
        const area = picker.querySelector(".picker-area");
        const before = [picker.hidden, more.getAttribute("aria-expanded"), more.getAttribute("aria-controls")];
        more.click();
        const opened = [picker.hidden, more.getAttribute("aria-expanded")];
        const swatch = body.querySelectorAll(".swatch")[2];
        const handle = () => area.getAttribute("aria-valuenow");
        const start = handle();
        swatch.click();
        const moved = [handle() !== start, swatch.getAttribute("aria-checked"), body.querySelector("#color-hex").value];
        const hex = body.querySelector("#color-hex");
        hex.value = "#808080";
        hex.dispatchEvent(new Event("input"));
        const typed = handle();
        await confirm();
        return { order, before, opened, moved, typed, label: swatch.getAttribute("aria-label"), result: await chosen };
        """,
    )
    assert shown["order"] == [
        "field-label",
        "swatches",
        "btn btn-secondary color-more",
        "color-picker",
        "field-label",
        "color-custom",
        "field-error",
    ]
    assert shown["before"] == [True, "false", "color-picker"] and shown["opened"] == [False, "true"]
    assert shown["moved"] == [True, "true", "#4363d8"]  # the palette and the hex field move the handles
    assert shown["typed"] == "0"
    assert shown["label"] == "ui.color.name.3 (#4363d8)"  # the name first, the code as detail
    assert shown["result"] == "#808080"


def test_every_palette_swatch_has_a_colour_name_in_both_languages_and_the_label_sits_on_its_own_line():
    for lang in ("en", "pt"):
        texts_lang = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        names = [texts_lang[f"ui.color.name.{n}"] for n in range(1, len(classes.PALETTE) + 1)]
        assert len(set(names)) == len(classes.PALETTE) and "" not in names
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".color-dialog .field-label { display: block; }" in css


@needs_node
def test_a_new_class_colour_moves_the_focus_to_an_empty_name_only():
    shown = dom_run(
        ("components", "class-panel.js"),
        PALETTE
        + """
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ per_class: {} }), headers: new Headers() });
        const root = document.createElement("div");
        document.body.append(root);
        mod.mountClassPanel(root, { id: "p1", type: "classification", classes: [] });
        const name = root.querySelector("#class-name");
        const pick = root.querySelector(".class-color-pick");
        const choose = async () => { pick.focus(); pick.click(); dialog().querySelector(".swatch").click(); await confirm(); };
        await choose();
        const empty = document.activeElement === name;
        name.value = "cat";
        await choose();
        const named = document.activeElement === pick;
        pick.focus();
        pick.click();
        dialog().querySelector(".dialog-head .btn").click();
        await tick();
        return { empty, named, cancelled: document.activeElement === pick, label: pick.getAttribute("aria-label"), text: pick.textContent };
        """,
    )
    assert shown == {
        "empty": True,
        "named": True,
        "cancelled": True,
        "label": "ui.class.color_button",
        "text": "",
    }
