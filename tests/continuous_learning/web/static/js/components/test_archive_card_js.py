# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "archive-card.js")

CARD = """
const calls = [];
let status = 200;
globalThis.fetch = async (url, init = {}) => {
  calls.push([String(url), init.method ?? "GET"]);
  return { ok: status < 400, status, json: async () => ({ code: "job_finished" }), headers: new Headers() };
};
const card = mod.createArchiveCard({ onCancel: (id) => calls.push(["cancel", id]), onDismiss() {}, onOpen() {}, folder: () => "/exports" });
const texts = () => card.element.querySelectorAll("p, h2").map((node) => node.textContent);
const job = (extra) => ({ id: "j1", kind: "import_project", params: { file: "a.clproj", images: false }, ...extra });
"""


@needs_node
def test_the_archive_card_cancels_an_import():
    shown = dom_run(
        MODULE,
        CARD
        + """
        card.update(job({ state: "running", progress: { phase: "images", done: 2, total: 4 } }));
        const running = texts();
        card.element.querySelector(".import-head .btn").click();
        return { running, calls };
        """,
    )
    assert "ui.archive.card.cancel_import_note" in shown["running"]
    assert "ui.archive.card.phase.images" in shown["running"]
    assert shown["calls"] == [["cancel", "j1"]]


@needs_node
def test_a_job_whose_cancel_was_asked_shows_cancelling_from_the_job():
    shown = dom_run(
        MODULE,
        CARD
        + """
        card.update(job({ state: "running", cancel_requested: true, progress: { phase: "images", done: 2, total: 4 } }));
        const button = card.element.querySelector(".import-head .btn");
        return { title: card.element.querySelector("h2").textContent, label: button.textContent, disabled: button.disabled };
        """,
    )
    assert shown == {
        "title": "ui.archive.card.cancelling",
        "label": "ui.archive.card.cancelling",
        "disabled": True,
    }


@needs_node
def test_a_file_of_a_project_that_never_had_images_says_nothing_about_images():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const result = { name: "Empty", project: "p3", restored: { images: 0, classes: 1 }, skipped: {} };
        card.update(job({ state: "done", result }));
        return card.element.querySelector(".archive-no-images") === null;
        """,
    )
    assert shown is True


@needs_node
def test_the_archive_card_reports_what_was_restored_and_skipped_and_a_file_without_images_says_so():
    shown = dom_run(
        MODULE,
        CARD
        + """
        const result = { name: "Cats", project: "p2", restored: { images: 0, classes: 2 }, skipped: { images_missing: 3, log: 1 } };
        card.update(job({ state: "done", result }));
        const done = [texts(), card.element.className];
        card.update(job({ id: "j2", state: "failed", error_code: "archive_invalid" }));
        const refused = texts();
        card.update(job({ id: "j3", state: "failed", error_code: "disk_full" }));
        return { done, refused, failed: texts() };
        """,
    )
    lines, tone = shown["done"]
    assert "ui.archive.card.no_images" in lines and "warn" in tone
    assert "ui.archive.card.restored: ui.archive.count.classes" in lines
    assert "ui.archive.card.skipped: ui.archive.skip.log, ui.archive.skip.images_missing" in lines
    # a refused file says why, once; any other failure adds that nothing was imported
    assert "ui.archive.card.import_nothing" not in shown["refused"]
    assert "ui.archive.card.import_nothing" in shown["failed"]


def test_every_refusal_of_an_archive_has_a_text():
    texts = json.loads((STATIC_DIR.parent.parent / "i18n" / "en.json").read_text(encoding="utf-8"))
    for code in (
        "archive_exists",
        "archive_folder_not_found",
        "archive_invalid",
        "archive_newer_format",
        "archive_damaged",
    ):
        assert f"error.{code}" in texts
