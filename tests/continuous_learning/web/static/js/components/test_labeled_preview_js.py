# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.data.importing.reference_split import KEEP_TO_MEASURE, examples_of

MODULE = ("components", "labeled-preview.js")

PAGE = """
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const requests = [];
let route = () => ({ status: 200, data: {} });
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ path: String(url), body });
  const { status, data } = route(String(url), body);
  return { ok: status < 400, status, json: async () => data, headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 10; i += 1) await tick(); await new Promise((done) => setTimeout(done, 5)); };
const group = (name, images, action = "new") => ({ name, label: name, images, masks: 0, example: `${name}.jpg`,
  suggestion: { action, class_id: null, name } });
const folder = (over = {}) => ({ anchor: "file", level: 1, suggested: { anchor: "file", level: 1 },
  levels: [{ anchor: "file", level: 1, names: 2, example: "hail" }, { anchor: "file", level: 2, names: 1, example: "set" }],
  groups: [group("hail", 6), group("snow", 4)], total_images: 10, total_masks: 0, unclassified: 0, ignored: 0,
  prefix: null, export: null, missing_count: 0, missing: [], ...over });
const csv = (over = {}) => ({ columns: ["file", "label"], file_column: "file", class_column: "label", guessed: true,
  groups: [group("hail", 6)], total_images: 6, rows: 6, unclassified: 0, prefix: null, missing_count: 0, missing: [], ...over });
const project = { id: "p1", name: "P", type: "classification", classes: [] };
const folderState = () => ({ kind: "folder", path: "/data/set", detectMasks: true, stripPrefix: false, type: "classification" });
const csvState = () => ({ kind: "csv", path: "/data/labels.csv", stripPrefix: false, type: "classification" });
const started = [];
const open = (state, first) => mod.openPreview(project, state, first, (job) => started.push(job), []);
const apply = async () => { document.querySelectorAll(".dialog-foot button").at(-1).click(); await settle(); };
"""


@needs_node
def test_a_folder_preview_is_requested_with_its_masks_prefix_and_level_only_when_one_was_chosen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.requestPreview("p1", { ...folderState(), confirmed: true });
        await mod.requestPreview("p1", { ...folderState(), anchor: "root", level: 2 });
        return requests;
        """,
    )
    first, second = shown
    assert first["path"] == "/api/projects/p1/labeled-import/folder/preview"
    assert first["body"] == {
        "path": "/data/set",
        "detect_masks": True,
        "strip_prefix": False,
        "confirmed": True,
        "type": "classification",
    }
    assert (
        second["body"]["anchor"] == "root"
        and second["body"]["level"] == 2
        and second["body"]["confirmed"] is False
    )


@needs_node
def test_a_csv_preview_sends_the_columns_and_delimiter_only_when_they_are_set():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.requestPreview("p1", csvState());
        await mod.requestPreview("p1", { ...csvState(), fileColumn: "f", classColumn: "c", delimiter: ";" });
        return requests;
        """,
    )
    first, second = shown
    assert first["path"] == "/api/projects/p1/labeled-import/csv/preview"
    assert first["body"] == {"path": "/data/labels.csv", "strip_prefix": False, "type": "classification"}
    assert (
        second["body"]["file_column"] == "f"
        and second["body"]["class_column"] == "c"
        and second["body"]["delimiter"] == ";"
    )


@needs_node
def test_the_dialog_shows_the_facts_the_level_choice_and_a_row_for_each_name():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open(folderState(), folder());
        const level = document.querySelector("#labeled-level");
        return { facts: document.querySelector(".labeled-facts").textContent, rows: document.querySelectorAll(".map-class").length,
          options: level.querySelectorAll("option").map((o) => o.getAttribute("value")), level: level.value,
          summary: document.querySelector(".labeled-summary").textContent };
        """,
    )
    assert shown["facts"] == "ui.labeled.facts.plain" and shown["rows"] == 2
    assert shown["options"] == ["file:1", "file:2"] and shown["level"] == "file:1"
    assert shown["summary"].startswith("ui.labeled.summary")


@needs_node
def test_the_summary_warns_of_the_files_that_cannot_be_read_only_when_there_are_some():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open(folderState(), folder());
        const none = document.querySelector(".labeled-summary").textContent;
        document.querySelector("dialog").remove();
        open(folderState(), folder({ unreadable: 2 }));
        return [none, document.querySelector(".labeled-summary").textContent];
        """,
    )
    assert "ui.labeled.unreadable" not in shown[0] and "ui.labeled.unreadable" in shown[1]


@needs_node
def test_a_folder_with_one_level_of_names_says_it_instead_of_offering_a_choice():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open(folderState(), folder({ levels: [{ anchor: "file", level: 1, names: 2, example: "hail" }] }));
        return [document.querySelector("#labeled-level") === null, document.querySelector("[data-labeled-level]")?.textContent];
        """,
    )
    assert shown == [True, "ui.labeled.level.label ui.labeled.level.file_parent · ui.labeled.level.names"]


@needs_node
def test_applying_sends_the_choices_the_conflict_rule_and_the_task_and_starts_the_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (path) => (path.endsWith("/labeled-import/folder") ? { status: 200, data: { id: "job9" } } : { status: 200, data: {} });
        open(folderState(), folder());
        document.querySelector("#labeled-conflicts-replace").dispatchEvent(new Event("change"));
        document.querySelector("#labeled-task-name").value = "Weekend";
        await apply();
        const sent = requests.find((r) => r.path === "/api/projects/p1/labeled-import/folder");
        return { sent, started, closed: document.querySelector("dialog") === null };
        """,
    )
    body = shown["sent"]["body"]
    assert (
        body["conflicts"] == "replace" and body["unclassified"] == "skip" and body["task_name"] == "Weekend"
    )
    assert body["choices"] == [
        {"name": "hail", "action": "new", "new_name": "hail"},
        {"name": "snow", "action": "new", "new_name": "snow"},
    ]
    assert body["anchor"] == "file" and body["level"] == 1 and body["detect_masks"] is True
    assert shown["started"] == [{"id": "job9"}] and shown["closed"] is True


@needs_node
def test_when_every_name_is_ignored_nothing_is_sent_and_the_dialog_says_there_is_nothing_to_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open(folderState(), folder({ groups: [group("a", 3, "ignore")], total_images: 3 }));
        await apply();
        return { failure: document.querySelectorAll(".field-error").at(-1).textContent, sent: requests.length, open: document.querySelector("dialog") !== null };
        """,
    )
    assert shown == {"failure": "ui.labeled.nothing", "sent": 0, "open": True}


@needs_node
def test_a_refusal_of_the_server_is_written_in_the_dialog_which_stays_open():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = () => ({ status: 409, data: { code: "project_busy", detail: "The project is busy" } });
        open(folderState(), folder());
        await apply();
        return { failure: document.querySelectorAll(".field-error").map((n) => n.textContent).filter(Boolean), started, open: document.querySelector("dialog") !== null };
        """,
    )
    assert shown == {"failure": ["The project is busy"], "started": [], "open": True}


@needs_node
def test_choosing_another_level_reads_the_preview_again_with_that_level_and_redraws_the_names():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (path) => ({ status: 200, data: folder({ anchor: "file", level: 2, groups: [group("set", 10)] }) });
        open(folderState(), folder());
        const level = document.querySelector("#labeled-level");
        level.value = "file:2";
        level.dispatchEvent(new Event("change"));
        await settle();
        return { request: requests[0], rows: document.querySelectorAll(".map-class").length };
        """,
    )
    assert shown["request"]["path"] == "/api/projects/p1/labeled-import/folder/preview"
    assert shown["request"]["body"]["anchor"] == "file" and shown["request"]["body"]["level"] == 2
    assert shown["rows"] == 1


@needs_node
def test_a_csv_dialog_offers_its_columns_and_a_delimiter_change_reads_it_again_without_the_columns():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = () => ({ status: 200, data: csv() });
        open(csvState(), csv({ guessed: false }));
        const note = document.querySelector('[role="status"].muted');
        const columns = document.querySelector("#labeled-file-column").querySelectorAll("option").map((o) => o.getAttribute("value"));
        const delimiter = document.querySelector("#labeled-delimiter");
        delimiter.value = ";";
        delimiter.dispatchEvent(new Event("change"));
        await settle();
        return { note: note.textContent, columns, request: requests[0].body, facts: document.querySelector(".labeled-facts").textContent };
        """,
    )
    assert shown["note"] == "ui.labeled.csv.not_recognised" and shown["columns"] == ["file", "label"]
    assert shown["request"]["delimiter"] == ";"
    assert "file_column" not in shown["request"] and "class_column" not in shown["request"]
    assert shown["facts"] == "ui.labeled.facts.csv"


@needs_node
def test_a_prefix_the_names_share_is_offered_and_stripping_it_reads_the_preview_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = () => ({ status: 200, data: folder({ prefix: "IMG_" }) });
        open(folderState(), folder({ prefix: "IMG_" }));
        const prefix = document.querySelector(".notice-info");
        const before = { hidden: prefix.hidden, label: prefix.querySelector("button").textContent };
        prefix.querySelector("button").click();
        await settle();
        return { before, strip: requests[0].body.strip_prefix, after: prefix.querySelector("button").textContent };
        """,
    )
    assert shown["before"] == {"hidden": False, "label": "ui.labeled.prefix.strip"}
    assert shown["strip"] is True and shown["after"] == "ui.labeled.prefix.keep"


@needs_node
def test_a_class_folder_preview_names_masks_and_other_files_only_when_the_folder_has_some():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const facts = (over) => {
          open(folderState(), folder(over));
          const text = document.querySelector(".labeled-facts").textContent;
          document.querySelector("dialog").querySelector(".dialog-foot button").click();
          return text;
        };
        return [facts({}), facts({ total_masks: 3 }), facts({ unclassified: 2, ignored: 1 })];
        """,
    )
    assert shown == [
        "ui.labeled.facts.plain",
        "ui.labeled.facts.folder",
        "ui.labeled.facts.plain ui.labeled.facts.unclassified ui.labeled.facts.ignored",
    ]


TAUGHT = """
const counts = () => document.querySelectorAll(".purpose-table tbody tr").map((row) => row.querySelectorAll(".map-num").map((cell) => cell.textContent));
"""


@needs_node
def test_the_purpose_counts_keep_the_margin_to_measure_of_the_apply():
    shown = dom_run(
        MODULE,
        PAGE
        + TAUGHT
        + """
        open(folderState(), folder({ groups: [group("hail", 20)], total_images: 20 }));
        return counts();
        """,
    )
    taught = examples_of(20, 10, KEEP_TO_MEASURE)
    assert shown == [[str(taught), str(20 - taught)]] and taught < 10


@needs_node
def test_the_anomaly_preview_teaches_from_normal_only_so_defect_has_no_example():
    shown = dom_run(
        MODULE,
        PAGE
        + TAUGHT
        + """
        const existing = (name, images, id) => ({ ...group(name, images), suggestion: { action: "existing", class_id: id, name } });
        const anomaly = { id: "p1", name: "P", type: "anomaly",
          classes: [{ id: "c001", name: "Normal", reserved: true }, { id: "c002", name: "Defect" }] };
        mod.openPreview(anomaly, folderState(), folder({ groups: [existing("Normal", 14, "c001"), existing("Defect", 12, "c002")],
          total_images: 26 }), () => {}, []);
        return counts();
        """,
    )
    taught = examples_of(14, 10, KEEP_TO_MEASURE)
    assert shown == [[str(taught), str(14 - taught)], ["0", "12"]]


@needs_node
def test_the_preview_of_a_folder_asks_about_masks_only_with_segmentation():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const ask = (type) => {
          mod.openPreview({ ...project, type }, folderState(), folder(), () => {}, []);
          const found = document.querySelector("#labeled-masks2") !== null;
          document.querySelectorAll("dialog").forEach((dialog) => dialog.remove());
          return found;
        };
        return [ask("classification"), ask("segmentation")];
        """,
    )
    assert shown == [False, True]


@needs_node
def test_the_choice_for_an_image_that_already_has_a_class_shows_only_when_the_project_has_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const hidden = (tasks) => {
          mod.openPreview(project, folderState(), folder(), () => {}, tasks);
          const fieldset = [...document.querySelectorAll(".labeled-conflicts")].at(-1);
          return fieldset.hidden;
        };
        return [hidden([]), hidden([{ name: "Task 1", images: 0 }]), hidden([{ name: "Task 1", images: 3 }])];
        """,
    )
    assert shown == [True, True, False]
