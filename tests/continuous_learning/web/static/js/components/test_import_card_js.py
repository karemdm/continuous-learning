# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "import-card.js")

PAGE = """
let cancels = 0;
const card = mod.createImportCard({ onCancel: () => { cancels += 1; } });
const q = (selector) => card.element.querySelector(selector);
const state = (over = {}) => ({ stage: "importing", source: "folder", path: "/data/Photos/", done: 5, total: 20,
  cancelling: false, ...over });
"""


@needs_node
def test_the_card_is_hidden_until_the_first_state_and_hidden_again_by_hide():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const start = card.element.hidden;
        card.update(state());
        const shownNow = card.element.hidden;
        card.hide();
        return { start, shownNow, end: card.element.hidden, live: q(".sr-only").textContent };
        """,
    )
    assert shown == {"start": True, "shownNow": False, "end": True, "live": ""}


@needs_node
def test_the_title_follows_the_stage_and_cancelling_wins():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const titles = {};
        for (const stage of ["sending", "queued", "scanning", "labeling", "frames", "importing"]) {
          card.update(state({ stage, bytesSent: 1, bytesTotal: 2 }));
          titles[stage] = q(".import-title").textContent;
        }
        card.update(state({ cancelling: true }));
        titles.cancelling = q(".import-title").textContent;
        card.update(state({ stage: "scanning", source: "video" }));
        titles.video = q(".import-title").textContent;
        return titles;
        """,
    )
    assert shown == {
        "sending": "ui.data.import.title.sending",
        "queued": "ui.data.import.title.queued",
        "scanning": "ui.data.import.title.scanning",
        "labeling": "ui.data.import.title.labeling",
        "frames": "ui.data.import.title.frames",
        "importing": "ui.data.import.title.importing",
        "cancelling": "ui.data.import.title.cancelling",
        "video": "ui.data.import.title.frames",
    }


@needs_node
def test_the_bar_shows_the_fraction_and_is_indeterminate_before_the_total_is_known():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        card.update(state({ done: 5, total: 20 }));
        const bar = q(".import-bar");
        const quarter = bar.value;
        card.update(state({ done: 0, total: 0 }));
        const unknown = { has: bar.hasAttribute("value"), line: q(".import-line").textContent };
        card.update(state({ stage: "scanning", done: 1200, total: 0 }));
        const listing = { has: bar.hasAttribute("value"), line: q(".import-line").textContent };
        card.update(state({ stage: "sending", bytesSent: 50, bytesTotal: 200 }));
        return { quarter, unknown, listing, sending: bar.value, line: q(".import-line").textContent };
        """,
    )
    assert shown["quarter"] == 25 and shown["unknown"] == {"has": False, "line": ""}
    assert shown["listing"] == {"has": False, "line": "ui.data.import.found"}
    assert shown["sending"] == 25 and shown["line"] == "ui.data.import.sent"


@needs_node
def test_the_source_line_names_the_last_folder_or_the_count_of_files():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const out = [];
        for (const over of [{}, { source: "upload", files: 3 }, { source: "csv", path: "C:\\\\a\\\\labels.csv" },
          { source: "boxes", format: "voc", path: "/x/Annotations" }, { source: "video", path: "/v/walk.mp4" }]) {
          card.update(state(over));
          out.push(q(".import-source").textContent);
        }
        return out;
        """,
    )
    assert shown == [
        "ui.data.import.from_folder",
        "ui.data.import.from_files",
        "ui.data.import.from_csv",
        "ui.data.import.from_boxes",
        "ui.data.import.from_video",
    ]


@needs_node
def test_the_batch_chip_and_the_time_left_show_only_when_they_mean_something():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        card.update(state({ batch: 1, batchCount: 1, eta: 0 }));
        const none = { batch: q(".import-batch").hidden, eta: q(".import-eta").textContent };
        card.update(state({ batch: 2, batchCount: 3, eta: 120 }));
        const some = { batch: q(".import-batch").hidden, eta: q(".import-eta").textContent !== "" };
        card.update(state({ batch: 2, batchCount: 3, eta: 120, stage: "scanning" }));
        const scanning = q(".import-eta").textContent;
        card.update(state({ eta: Infinity }));
        return { none, some, scanning, infinite: q(".import-eta").textContent };
        """,
    )
    assert shown["none"] == {"batch": True, "eta": ""}
    assert shown["some"] == {"batch": False, "eta": True}
    assert shown["scanning"] == "" and shown["infinite"] == ""


@needs_node
def test_cancel_calls_the_handler_and_is_disabled_while_cancelling():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        card.update(state());
        const button = q("button");
        button.click();
        const before = { disabled: button.disabled, text: button.lastElementChild.textContent };
        card.update(state({ cancelling: true }));
        return { cancels, before, after: { disabled: button.disabled, text: button.lastElementChild.textContent } };
        """,
    )
    assert shown["cancels"] == 1
    assert shown["before"] == {"disabled": False, "text": "ui.data.import.cancel"}
    assert shown["after"] == {"disabled": True, "text": "ui.data.import.cancelling"}


@needs_node
def test_the_screen_reader_line_changes_only_when_the_phase_changes():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const live = q(".sr-only");
        card.update(state({ done: 1 }));
        live.textContent = "marker";
        card.update(state({ done: 2 }));
        const samePhase = live.textContent;
        card.update(state({ stage: "scanning" }));
        return { samePhase, newPhase: live.textContent };
        """,
    )
    assert shown == {"samePhase": "marker", "newPhase": "ui.data.import.title.scanning"}


@needs_node
def test_the_count_of_the_labels_is_not_the_count_of_the_images_it_follows():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        card.update(state({ done: 132, total: 132 }));
        const images = q(".import-line").textContent;
        card.update(state({ stage: "labeling", unit: "labels", done: 6, total: 60 }));
        return { images, labels: q(".import-line").textContent, bar: q(".import-bar").value };
        """,
    )
    assert shown == {
        "images": "ui.data.import.progress",
        "labels": "ui.data.import.labeling_progress",
        "bar": 100,
    }
