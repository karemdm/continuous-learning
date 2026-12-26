# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.projects.project_models import CLASS_DESCRIPTION_MAX

MODULE = ("components", "class-describe.js")

SERVER = """
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const requests = [];
let refuse = null;
globalThis.fetch = async (url, init = {}) => {
  requests.push([init.method, String(url), JSON.parse(init.body)]);
  const data = refuse ? { code: refuse } : { id: "c1", name: "cat", description: JSON.parse(init.body).description };
  return { ok: !refuse, status: refuse ? 400 : 200, json: async () => data, headers: new Headers() };
};
const saved = [];
const press = async () => { document.querySelector("dialog .dialog-foot .btn-primary").click(); await tick(); await tick(); };
"""


@needs_node
def test_the_field_stops_at_the_limit_of_the_api():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        mod.describeClass("/api/projects/p1/types/detection/classes", { id: "c1", name: "cat", description: "a pet" }, () => {});
        const field = document.querySelector("#class-description");
        return [mod.DESCRIPTION_MAX, field.maxLength, field.value];
        """,
    )
    assert shown == [CLASS_DESCRIPTION_MAX, CLASS_DESCRIPTION_MAX, "a pet"]


@needs_node
def test_the_description_is_sent_to_the_class_and_a_refusal_keeps_the_dialog_open():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        mod.describeClass("/api/projects/p1/types/detection/classes", { id: "c1", name: "cat" }, (item) => saved.push(item));
        const dialog = document.querySelector("dialog");
        const field = document.querySelector("#class-description");
        field.value = "too long";
        refuse = "text_too_long";
        await press();
        const refused = [dialog.open, field.getAttribute("aria-invalid"), saved.length];
        refuse = null;
        field.value = "a small pet";
        await press();
        return { refused, closed: dialog.open, saved, requests };
        """,
    )
    assert shown["refused"] == [True, "true", 0]
    assert shown["closed"] is False
    assert shown["saved"] == [{"id": "c1", "name": "cat", "description": "a small pet"}]
    assert shown["requests"][-1] == [
        "PATCH",
        "/api/projects/p1/types/detection/classes/c1",
        {"description": "a small pet"},
    ]


@needs_node
def test_both_rows_of_settings_classes_open_the_dialog_from_their_own_button():
    shown = dom_run(
        ("components", "class-row.js"),
        """
        const opened = [];
        const handlers = { describe: (item) => opened.push(item.id), rename() {}, recolor() {}, move() {}, remove() {} };
        const rows = [
          mod.classRow({ id: "n", name: "Normal", color: "#00ff00", reserved: true }, 0, 2, 3, handlers),
          mod.classRow({ id: "c1", name: "cat", color: "#ff0000" }, 1, 2, 3, handlers),
        ];
        rows.forEach((row) => row.querySelector('[aria-label="ui.class.describe"]').click());
        return opened;
        """,
    )
    assert shown == ["n", "c1"]


def test_the_words_of_the_dialog_exist_in_both_languages():
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("title", "intro", "label", "save"):
            assert words[f"ui.class.description_{key}"]
        assert words["ui.class.describe"]
