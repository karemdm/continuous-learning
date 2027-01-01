# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

MODULE = ("components", "import-report.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
CARD_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "import-card.js").as_uri())
ENGLISH = json.dumps(str(STATIC_DIR.parents[1] / "i18n" / "en.json"))

SETUP = (
    """
const english = """
    + ENGLISH
    + """;
globalThis.fetch = async () => {
  const words = JSON.parse((await import("node:fs")).readFileSync(english, "utf-8"));
  return { ok: true, status: 200, json: async () => words, headers: new Headers() };
};
await (await import("""
    + I18N_URL
    + """)).setLanguage("en", false);
const timers = [];
globalThis.setTimeout = (fn, ms) => timers.push([fn, ms]);
const counts = (more) => ({ added: 3, duplicates: 0, refused: 0, ignored: 0, total: 3, masks: 0, masks_unsure: 0, ...more });
const report = (more) => mod.createImportReport({ state: "done", source: "folder", path: "C:/data/Photos", known: true, counts: counts({}), refused: [], duplicates: [], ignored: [], ...more }, { onShowNew() {}, onDismiss() {} });
const run = () => timers.splice(0).forEach(([fn]) => fn());
let hovered = null;
const matches = Element.prototype.matches;
Element.prototype.matches = function (selector) {
  return selector.includes(":hover") ? this === hovered : matches.call(this, selector);
};
"""
)


@needs_node
def test_the_import_report_is_one_line_with_the_folder_name_and_the_details_on_demand():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = report({});
        const more = made.querySelector(".report-more");
        const toggle = made.querySelector("[aria-expanded]");
        const closed = [more.hidden, toggle.getAttribute("aria-expanded")];
        toggle.click();
        const cards = await import("""
        + CARD_URL
        + """);
        const card = cards.createImportCard({ onCancel() {} });
        card.update({ stage: "importing", source: "folder", path: "C:/data/Photos", done: 1, total: 3 });
        return {
          cls: made.className, line: made.querySelector("h2").textContent, closed, open: [more.hidden, toggle.getAttribute("aria-expanded")],
          source: more.querySelector(".report-note")?.textContent ?? null, whole: more.querySelector(".path-line").textContent, card: card.element.querySelector(".import-source").textContent,
        };
        """,
    )
    assert shown["cls"] == "report report-compact report-ok"
    assert shown["line"] == "Import finished: 3 added."
    assert shown["closed"] == [True, "false"] and shown["open"] == [False, "true"]
    # the card names the folder; the details give the whole path once, with no line naming the folder above it
    assert shown["source"] is None and shown["card"] == "From the folder Photos"
    assert (
        shown["whole"] == "Source: C:/data/PhotosCopy path"
    )  # the details give the whole path to read and copy
    assert ".report-more[hidden] { display: none; }" in read_static("css", "data.css")


@needs_node
def test_the_line_of_a_folder_with_no_image_says_the_files_were_ignored():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = report({ counts: counts({ added: 0, ignored: 2, total: 0 }), ignored: ["a.txt", "b.pdf"] });
        return made.querySelector("h2").textContent;
        """,
    )
    assert shown == "Import finished: 0 added and 2 files ignored (not images)."


@needs_node
def test_images_whose_file_came_back_are_said_restored_not_duplicates():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = report({ counts: counts({ added: 0, restored: 40, total: 40 }) });
        const figures = [...made.querySelectorAll(".report-more *")].map((node) => node.textContent);
        return { line: made.querySelector("h2").textContent, cls: made.className, restored: figures.some((text) => text === "Restored") };
        """,
    )
    assert shown["line"] == "Import finished: 0 added and 40 restored."
    assert shown["cls"] == "report report-compact report-ok" and shown["restored"] is True


@needs_node
def test_labels_put_on_images_the_project_had_are_not_said_as_an_import_of_nothing():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const labeled = report({ counts: counts({ added: 0, duplicates: 40, total: 40 }), labels: { set: 40, replaced: 0, kept: 0, classes_created: [], conflicts: [], missing: [] } });
        const plain = report({ counts: counts({ added: 0, duplicates: 40, total: 40 }) });
        return [labeled.querySelector("h2").textContent, plain.querySelector("h2").textContent];
        """,
    )
    assert shown == [
        "Labels imported: 40 labels on images already in the project.",
        "Import finished: 0 added and 40 duplicates.",
    ]


@needs_node
def test_the_frames_a_video_skipped_as_nearly_equal_are_counted():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = report({ source: "video", path: "C:/v/walk.mp4", counts: counts({ added: 8, total: 8, similar: 12 }) });
        const figure = made.querySelector(".figure-dup");
        return { line: made.querySelector("h2").textContent, figure: figure.textContent, hint: figure.title };
        """,
    )
    assert shown["line"] == "Import finished: 8 added and 12 nearly equal frames skipped."
    assert shown["figure"] == "12Nearly equal frames skipped"
    assert "without “Skip nearly equal frames”" in shown["hint"]


@needs_node
def test_a_clean_import_report_becomes_a_toast_once_scrolled_past():
    """The import report kept a row above the images until it was hidden."""
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const docked = (made) => made.classList.contains("report-docked");
        const clean = report({});
        document.body.append(clean);
        const delay = timers[0][1];
        run();
        const inSight = docked(clean);  // at the top of the page it keeps its place
        document.body.rect = { top: -300, bottom: -200, left: 0, right: 100, width: 100, height: 100 };
        hovered = clean;
        run();
        const hover = docked(clean);  // a report under the pointer waits
        hovered = null;
        run();
        const after = docked(clean);
        const kept = document.body.style.minBlockSize;  // its place keeps its height: the page does not move
        clean.querySelector("[aria-expanded]").click();  // Details brings it back into the page
        const back = docked(clean);
        run();
        const open = docked(clean);  // a report with its details open waits
        timers.splice(0);
        const warned = report({ counts: counts({ refused: 2 }), refused: [{ name: "a.txt", code: "not_an_image", params: {} }] });
        document.body.append(warned);
        return { delay, inSight, hover, after, kept, back, open, warned: timers.length };
        """,
    )
    assert shown == {
        "delay": 10000,
        "inSight": False,
        "hover": False,
        "after": True,
        "kept": "100px",
        "back": False,
        "open": False,
        "warned": 0,
    }


def test_a_docked_report_is_a_toast_from_768_px_that_keeps_its_line_on_one_line():
    css = read_static("css", "data.css")
    docked = css[css.index("@media (min-width: 768px) {\n  .report-docked {") :].split("\n}\n")[0]
    assert "position: fixed;" in docked and "inline-size: max-content;" in docked
    assert ":has(> .report-docked)" not in css


@needs_node
def test_a_report_that_became_a_toast_goes_away_by_itself_unless_it_is_in_use():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        globalThis.matchMedia = () => ({ matches: true, addEventListener() {}, removeEventListener() {} });
        let closed = 0;
        const build = () => mod.createImportReport({ state: "done", source: "folder", path: "C:/data/Photos", known: true,
          counts: counts({}), refused: [], duplicates: [], ignored: [] }, { onShowNew() {}, onDismiss() { closed += 1; } });
        const made = build();
        document.body.append(made);
        document.body.rect = { top: -300, bottom: -200, left: 0, right: 100, width: 100, height: 100 };
        run();  // docks
        const docked = made.classList.contains("report-docked");
        hovered = made;
        run();  // under the pointer: waits
        const waiting = closed;
        hovered = null;
        run();
        const after = closed;
        const freed = !document.body.style.minBlockSize;  // a closed toast gives its place back
        const taken = build();
        document.body.append(taken);
        run();
        taken.querySelector("[aria-expanded]").click();  // Details brings it back into the page: it stays
        run();
        const again = build();
        document.body.append(again);
        run();  // docks
        document.body.rect = { top: 0, bottom: 100, left: 0, right: 100, width: 100, height: 100 };
        run();  // its place is back on screen: it goes back there instead of closing
        const home = !again.classList.contains("report-docked") && !document.body.style.minBlockSize;
        return { docked, waiting, after, freed, kept: closed, home };
        """,
    )
    assert shown == {"docked": True, "waiting": 0, "after": 1, "freed": True, "kept": 1, "home": True}


@needs_node
def test_duplicates_say_each_reason_once_over_the_paths_of_their_files():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const duplicates = [
          { name: "a.jpg", path: "train/a.jpg", alias: false },
          { name: "a.jpg", path: "val/a.jpg", alias: false },
          { name: "b.jpg", path: "b.jpg", alias: true },
        ];
        const card = report({ counts: counts({ duplicates: 3 }), duplicates });
        const list = card.querySelector(".refused-details-dup");
        return list.querySelectorAll("li").map((item) => [item.className, item.textContent]);
        """,
    )
    assert shown == [
        ["refused-heading", "Already in the project (same content)."],
        ["refused-item", "train/a.jpg"],
        ["refused-item", "val/a.jpg"],
        [
            "refused-heading",
            "Already in the project (same content); this name was added to it as another name.",
        ],
        ["refused-item", "b.jpg"],
    ]


@needs_node
def test_the_folders_that_could_not_be_read_are_counted_and_listed_with_why():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = report({ counts: counts({ unreadable: 2 }), unreadable: ["locked", "a/very/deep"], unreadableOmitted: 0 });
        const lists = [...card.querySelectorAll("details")].map((item) => item.querySelector("summary").textContent);
        const tile = [...card.querySelectorAll(".figure")].map((item) => item.textContent).find((text) => text.includes("read"));
        const rows = card.querySelectorAll(".refused-item").map((item) => item.textContent);
        return { line: card.querySelector("h2").textContent, lists, tile, rows };
        """,
    )
    assert shown["line"] == (
        "Import finished: 3 added and 2 folders could not be read (no permission or path too long)."
    )
    assert shown["lists"] == ["Folders not read (2)"] and shown["tile"] == "2Folders not read"
    assert shown["rows"][0] == "lockedCould not be listed: no permission, or the path is too long."


@needs_node
def test_a_data_folder_of_the_app_left_out_is_said_in_the_line_and_the_details():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const card = report({ dataFolders: ["cl-data"] });
        return { line: card.querySelector("h2").textContent, notes: card.querySelectorAll(".report-note").map((item) => item.textContent) };
        """,
    )
    assert shown["line"] == "Import finished: 3 added and 1 data folder of the app left out."
    assert (
        "The data folder of the app found inside was left out (cl-data): its copies and thumbnails are not images to import."
        in shown["notes"]
    )
