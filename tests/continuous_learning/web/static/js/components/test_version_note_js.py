# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.ml.versions.history import NOTE_MAX
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "version-note.js")
LIST_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "version-list.js").as_uri())

SERVER = """
Object.defineProperty(Element.prototype, "options", { get() { return this.querySelectorAll("option"); } });
const asked = [];
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push([init.method ?? "GET", path, init.body ? JSON.parse(init.body) : null]);
  const body = path.includes("version-history") ? { notes: { 2: "baseline" } } : path.includes("/rounds") ? { rounds: [] }
    : path.endsWith("/note") ? { note: JSON.parse(init.body).note } : null;
  return { ok: body !== null, status: body ? 200 : 404, headers: new Headers(), json: async () => body ?? { code: "not_found" } };
};
"""


@needs_node
def test_the_field_stops_at_the_limit_of_the_api():
    shown = dom_run(
        MODULE,
        """
        mod.editNote("/api/projects/p1/types/classification", 2, "baseline", () => {});
        const field = document.querySelector("dialog #version-note");
        return [mod.NOTE_MAX, field.maxLength, field.localName, field.value];
        """,
    )
    assert shown == [NOTE_MAX, NOTE_MAX, "textarea", "baseline"]


@needs_node
def test_the_note_is_sent_to_its_version():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const saved = [];
        mod.editNote("/api/projects/p1/types/classification", 2, undefined, (note) => saved.push(note));
        const dialog = document.querySelector("dialog");
        dialog.querySelector("#version-note").value = "after the cracks";
        dialog.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        return [asked, saved];
        """,
    )
    assert shown == [
        [["PUT", "/api/projects/p1/types/classification/models/2/note", {"note": "after the cracks"}]],
        ["after the cracks"],
    ]


@needs_node
def test_the_card_and_the_table_show_the_note():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const { createVersionList } = await import("""
        + LIST_URL
        + """);
        const models = [1, 2].map((number) => ({ number, family: "f", type: "detection", approach: "memory", created: "2026-01-01" }));
        const ctx = { project: { id: "p1", type: "detection", classes: [] }, base: "/api/projects/p1/types/detection", families: [], info: () => ({ models }), current: () => 2, openTrain() {}, openRun() {}, reload() {} };
        const tab = createVersionList(ctx).element;
        await tick();
        const head = tab.querySelector(".run-card .run-head");
        const line = head.parentNode.children[head.parentNode.children.indexOf(head) + 1];
        return [line.querySelector(".version-note-text").textContent, [...tab.querySelectorAll(".version-row-note")].map((note) => note.textContent)];
        """,
    )
    assert shown == ["baseline", ["baseline"]]
