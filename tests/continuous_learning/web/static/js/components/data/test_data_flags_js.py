from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "data", "data-flags.js")

PAGE = """
globalThis.CSS = { escape: (v) => String(v) };
const requests = [];
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  const data = String(url).endsWith("/marks")
    ? { flagged: 2, checked: 3, not_checked: 4, open_notes: 1 }
    : String(url).endsWith("/geometry-issues?limit=0") ? { image_count: 5 } : { ids: body?.ids ?? [] };
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const root = document.createElement("div");
const filters = document.createElement("div");
filters.id = "data-class-filters";
const row = document.createElement("div");
row.className = "data-filter-row";
const legend = document.createElement("div");
row.append(legend);
filters.append(row);
const bar = document.createElement("div");
bar.id = "selection-bar";
const remove = document.createElement("button");
remove.id = "selection-remove";
bar.append(remove);
const more = document.createElement("ul");
more.id = "selection-more-list";
bar.append(more);
root.append(filters, bar);
const scopes = [];
let selected = [];
const grid = document.createElement("div");
const s = {
  project: { id: "p1", type: "detection" },
  filter: { kind: "all", classIds: [] },
  q: (selector) => root.querySelector(selector),
  legend: { element: legend },
  marks: { flagged: false, checked: null, issues: false, notes: false },
  tags: { names: [], mode: "any" },
  scope: { task: null, job: null },
  ids: [],
  nameText: "", order: { key: "added", descending: false },
  grid: { element: grid, setScope: (q) => scopes.push(q), readSelected: async () => selected,
    loadedImages: () => selected },
};
const chip = (id) => root.querySelector(`[data-marks="${id}"]`);
const pressed = () => ["flagged", "checked", "not_checked", "notes",
  "issues"].map((id) => chip(id).getAttribute("aria-pressed"));
const dialog = () => document.querySelector("dialog");
const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };
"""


@needs_node
def test_the_filter_chips_and_the_flag_button_are_built_with_the_counts_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildFlags(s);
        await settle();
        const flagButton = root.querySelector("#selection-flag");
        const order = more.children.map((node) => node.children[0].id);
        return { counts: s.markCounts, issues: s.issueCount, order,
          chips: root.querySelectorAll(".flag-chip").length,
          titles: root.querySelectorAll(".flag-chip[data-marks]").map((chip) => chip.title),
                 urls: requests.map((r) => r.url), pressed: pressed(), icon: Boolean(flagButton) };
        """,
    )
    assert shown["counts"] == {"flagged": 2, "checked": 3, "not_checked": 4, "open_notes": 1}
    assert shown["issues"] == 5
    assert shown["order"] == ["selection-flag"]
    assert shown["chips"] == 5
    assert shown["titles"] == [  # one short tooltip per chip
        "ui.flags.filter_flagged_help",
        "ui.notes.filter_help",  # next to Flagged
        "ui.flags.filter_checked_help",
        "ui.flags.filter_not_checked_help",
        "ui.checks.chip_help",
    ]
    assert "/api/projects/p1/types/detection/marks" in shown["urls"]
    assert shown["pressed"] == ["false"] * 5


@needs_node
def test_the_geometry_chip_only_exists_on_object_types():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.project = { id: "p1", type: "classification" };
        mod.buildFlags(s);
        return [root.querySelectorAll(".flag-chip").length, s.issuesChip];
        """,
    )
    assert shown == [4, None]


@needs_node
def test_a_chip_filters_the_list_and_checked_and_not_checked_take_each_others_place():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildFlags(s);
        const steps = [];
        for (const id of ["flagged", "checked", "not_checked", "not_checked", "notes", "issues"]) {
          chip(id).click();
          steps.push([id, pressed(), scopes.at(-1)]);
        }
        mod.clearMarks(s);
        return { steps, marks: s.marks, cleared: pressed(), calls: scopes.length };
        """,
    )
    steps = {i: step for i, step in enumerate(shown["steps"])}
    assert steps[0][2] == {"type": "detection", "flagged": "true"}
    assert steps[1][1][1:3] == ["true", "false"] and steps[1][2]["checked"] == "true"
    assert steps[2][1][1:3] == ["false", "true"] and steps[2][2]["checked"] == "false"
    assert "checked" not in steps[3][2]
    assert steps[4][2]["open_notes"] == "true" and steps[4][1][3] == "true"
    assert steps[5][2]["geometry_issues"] == "true" and steps[5][1][4] == "true"
    assert shown["cleared"] == ["false"] * 5 and shown["calls"] == 7


@needs_node
def test_the_flag_button_asks_for_a_selection_then_flags_or_unflags_the_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildFlags(s);
        const button = root.querySelector("#selection-flag");
        button.click();
        await settle();
        const empty = dialog().textContent.includes("ui.flags.no_selection");
        dialog().close();
        document.body.querySelectorAll("dialog").forEach((d) => d.remove());
        selected = [{ id: "i1", flag: null }, { id: "i2", flag: { note: "blur", at: "t" } }];
        button.click();
        await settle();
        const labels = dialog().querySelectorAll("button").map((b) => b.textContent);
        dialog().querySelector(".flag-note").value = "dark";
        dialog().querySelectorAll("button").find((b) => b.textContent === "ui.flags.flag").click();
        await settle();
        const added = requests.find((r) => r.url.endsWith("/flags/add"));
        return { empty, labels, added: added.body, images: selected.map((i) => i.flag?.note ?? null) };
        """,
    )
    assert shown["empty"] is True
    assert "ui.flags.unflag_n" in shown["labels"] and "ui.flags.flag" in shown["labels"]
    assert shown["added"] == {"ids": ["i1", "i2"], "note": "dark"}
    assert shown["images"] == ["dark", "dark"]


@needs_node
def test_removing_a_flag_while_filtering_by_flag_reads_the_list_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const image = { id: "i1", flag: { note: "x", at: "t" } };
        selected = [image];
        s.marks = { flagged: true, checked: null, issues: false, notes: false };
        const done = await mod.saveFlag(s, { kind: "remove", ids: ["i1"] });
        await settle();
        return { done, flag: image.flag, scopes: scopes.length,
          counts: requests.filter((r) => r.url.endsWith("/marks")).length };
        """,
    )
    assert shown == {"done": True, "flag": None, "scopes": 1, "counts": 1}


@needs_node
def test_the_chips_and_the_flag_button_follow_a_change_of_language():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.buildFlags(s);
        await settle();
        const text = root.querySelector(".selection-flag-text");
        text.textContent = "old";
        chip("flagged").querySelector(".flag-chip-text").textContent = "old";
        mod.paintFlagsLanguage(s);
        return [text.textContent, chip("flagged").querySelector(".flag-chip-text").textContent,
                root.querySelector(".flag-filter").getAttribute("aria-label")];
        """,
    )
    assert shown == ["ui.flags.button", "ui.flags.filter_count", "ui.flags.filter"]
