from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.data.importing.reference_split import KEEP_TO_MEASURE, examples_of

MODULE = ("components", "data", "data-masks.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
let found = [{ value: 0, images: 5 }, { value: 1, images: 4 }, { value: 2, images: 3 },
  { value: 300, images: 1 }];
let created = 0;
const answer = (ok, status, data) => ({ ok, status, json: async () => data, headers: new Headers() });
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: path, method: init.method ?? "GET", body });
  if (init.method === "POST" && path.endsWith("/classes")) {
    created += 1;
    return answer(true, 200, { id: `new${created}` });
  }
  if (init.method === "POST") {
    return answer(true, 200, { id: "j1", kind: "paired_masks" });
  }
  if (path.endsWith("/classes")) {
    return answer(true, 200, { classes: [{ id: "c9", name: "Leaf" }] });
  }
  return answer(true, 200, { values: found });
};
const jobs = [];
const project = { id: "p1", typeList: [{ id: "segmentation" }] };
const dialog = () => document.querySelector("dialog");
const rows = () => dialog().querySelectorAll(".paired-table tbody tr");
const select = (row) => row.querySelector("select");
const nameBox = (row) => row.querySelector("input");
const choose = (row, value) => {
  select(row).value = value;
  select(row).dispatchEvent(new Event("change", { bubbles: true }));
};
const confirm = async () => {
  dialog().querySelectorAll("button").find((b) => b.textContent === "ui.pairedmasks.confirm").click();
  for (let i = 0; i < 8; i++) { await tick(); }
};
const error = () => dialog().querySelector(".field-error").textContent;
const posts = () => requests.filter((r) => r.method === "POST");
"""


@needs_node
def test_a_value_up_to_255_is_a_grey_level_and_a_larger_one_packs_red_green_and_blue():
    shown = dom_run(
        MODULE,
        "return [0, 200, 255, 256, 0xff8040].map((value) => mod.valueColour(value));",
    )
    assert shown == [
        "rgb(0, 0, 0)",
        "rgb(200, 200, 200)",
        "rgb(255, 255, 255)",
        "rgb(0, 1, 0)",
        "rgb(255, 128, 64)",
    ]


@needs_node
def test_masks_kept_for_an_anomaly_project_only_ask_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.offerPairedMasks({ id: "p1", typeList: [{ id: "anomaly" }] }, (job) => jobs.push(job));
        await mod.offerPairedMasks({ id: "p1" }, (job) => jobs.push(job));
        return { requests: requests.length, dialogs: document.querySelectorAll("dialog").length };
        """,
    )
    assert shown == {"requests": 0, "dialogs": 0}


@needs_node
def test_no_pixel_values_found_opens_no_dialog():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        found = [];
        await mod.offerPairedMasks(project, (job) => jobs.push(job));
        return { urls: requests.map((r) => r.url), dialogs: document.querySelectorAll("dialog").length };
        """,
    )
    assert len(shown["urls"]) == 2 and shown["dialogs"] == 0
    assert any(url.endswith("/paired-masks") for url in shown["urls"])


@needs_node
def test_the_dialog_lists_each_value_with_background_for_zero_and_a_new_class_for_the_others():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.offerPairedMasks(project, (job) => jobs.push(job));
        const list = rows().map((row) => ({
          value: row.querySelectorAll("th span")[1].textContent,
          swatchHidden: row.querySelector(".paired-swatch").hidden,
          choice: select(row).value,
          options: select(row).querySelectorAll("option").map((o) => o.textContent),
          nameHidden: nameBox(row).hidden,
          name: nameBox(row).getAttribute("value"),
        }));
        return { title: dialog().querySelector(".dialog-title").textContent, list };
        """,
    )
    assert shown["title"] == "ui.pairedmasks.title"
    values = [item["value"] for item in shown["list"]]
    assert values == ["0", "1", "2", "300"]
    assert [item["choice"] for item in shown["list"]] == ["", "new", "new", "new"]
    assert [item["swatchHidden"] for item in shown["list"]] == [True, True, True, False]
    assert [item["nameHidden"] for item in shown["list"]] == [True, False, False, False]
    assert shown["list"][1]["options"] == ["ui.pairedmasks.background", "Leaf", "ui.labeled.choice.new"]
    assert shown["list"][1]["name"] == "ui.pairedmasks.new_name"


@needs_node
def test_confirming_with_only_background_or_with_an_empty_new_name_is_refused_in_the_dialog():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.offerPairedMasks(project, (job) => jobs.push(job));
        const list = rows();
        list.slice(1).forEach((row) => choose(row, ""));
        await confirm();
        const none = error();
        choose(list[1], "new");
        nameBox(list[1]).value = "   ";
        await confirm();
        return { none, empty: error(), posts: posts().length, open: dialog().open };
        """,
    )
    assert shown == {
        "none": "ui.pairedmasks.none",
        "empty": "ui.pairedmasks.empty_name",
        "posts": 0,
        "open": True,
    }


@needs_node
def test_confirming_creates_each_new_class_once_and_queues_the_job_with_the_class_of_every_value():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        await mod.offerPairedMasks(project, (job) => jobs.push(job));
        const list = rows();
        nameBox(list[1]).value = " Rose ";
        choose(list[2], "c9");
        nameBox(list[3]).value = "Rose";
        await confirm();
        await new Promise((done) => setTimeout(done, 5));
        return { posts: posts(), jobs, open: dialog() === null };
        """,
    )
    classes = [p for p in shown["posts"] if p["url"].endswith("/classes")]
    assert [p["body"] for p in classes] == [{"name": "Rose", "color": None}]
    queued = [p for p in shown["posts"] if p["url"].endswith("/paired-masks")]
    assert len(queued) == 1
    assert queued[0]["body"]["values"] == [
        {"value": 1, "class_id": "new1"},
        {"value": 2, "class_id": "c9"},
        {"value": 300, "class_id": "new1"},
    ]
    assert shown["jobs"] == [{"id": "j1", "kind": "paired_masks"}]


@needs_node
def test_the_purpose_counts_keep_the_margin_to_measure_of_the_apply():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        found = [{ value: 0, images: 5 }, { value: 1, images: 20 }];
        await mod.offerPairedMasks(project, () => {});
        const cells = (row) => row.querySelectorAll(".map-num").map((c) => c.textContent);
        return dialog().querySelectorAll(".purpose-table tbody tr").map(cells);
        """,
    )
    taught = examples_of(20, 10, KEEP_TO_MEASURE)
    assert shown == [[str(taught), str(20 - taught)]] and taught < 10
