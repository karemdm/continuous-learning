from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "components-card.js")

SETUP = """
const calls = [];
let jobs = [];
let ml = { kind: "managed", python: "3.12.1", extras: [{ id: "ml", families: ["f1"] }, { id: "sam",
  families: ["f1", "f2"] }] };
let families = [
  { id: "f1", name: { en: "Alpha Net" }, functionality: "detection" },
  { id: "f2", name: { en: "Beta Net" }, functionality: "segmentation" },
];
let action = () => ({ id: "e1" });
let job = () => ({ id: "e1", state: "done" });
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : null });
  const out = path === "/api/envs" ? { ml }
    : path === "/api/families" ? { families }
    : path.startsWith("/api/jobs?") ? { jobs }
    : path.startsWith("/api/jobs/") ? job(path)
    : action(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const reloads = [];
const load = async () => {
  const sections = await mod.componentSections({ reload: () => reloads.push(true),
    signal: new AbortController().signal });
  const page = document.createElement("div");
  page.append(...sections);
  document.body.append(page);
  await tick();
  return { sections, page, env: page.querySelector('[data-storage-block="env"]'),
    list: page.querySelector("[data-component-list]") };
};
const rows = (page) => [...page.querySelectorAll(".storage-row")];
const dialog = () => document.body.querySelector("dialog");
const typeSearch = (page, text) => {
  const search = page.querySelector("[data-component-search]");
  search.value = text;
  search.dispatchEvent(new Event("input", { bubbles: true }));
};
const visible = (page) => rows(page).filter((row) => !row.hidden).map((row) => row.dataset.extra);
"""


@needs_node
def test_the_sections_are_the_environment_block_and_the_components_block():
    script = (
        SETUP
        + """
    const { sections } = await load();
    return sections.map((node) => node.dataset.storageBlock);
    """
    )
    assert dom_run(MODULE, script) == ["env", "components"]


@needs_node
def test_a_managed_environment_shows_its_kind_python_and_the_rebuild_and_delete_buttons():
    script = (
        SETUP
        + """
    const { env } = await load();
    return {
      kind: env.querySelector("[data-env-kind]").dataset.envKind,
        text: env.querySelector("[data-env-kind]").textContent,
      python: env.querySelectorAll("dd")[1].textContent,
      buttons: [...env.querySelectorAll("[data-env]")].map((b) => b.dataset.env),
        note: env.querySelectorAll("p.muted").length,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "kind": "managed",
        "text": "ui.components.env.kind.managed",
        "python": "3.12.1",
        "buttons": ["rebuild", "delete"],
        "note": 1,
    }


@needs_node
def test_an_environment_the_app_does_not_manage_has_no_buttons_and_explains_why_and_no_remove_buttons():
    script = (
        SETUP
        + """
    ml = { kind: "system", python: "", extras: [{ id: "ml", families: [] }] };
    const { env, page } = await load();
    return {
      buttons: env.querySelectorAll("[data-env]").length, python: env.querySelectorAll("dd")[1].textContent,
      notes: [...env.querySelectorAll("p.muted")].map((p) => p.textContent),
        remove: page.querySelectorAll('[data-component="remove"]').length,
      help: page.querySelector('[data-storage-block="components"] p.muted').textContent,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "buttons": 0,
        "python": "ui.components.env.unknown",
        "notes": ["ui.components.env.help", "ui.components.env.note.system"],
        "remove": 0,
        "help": "ui.components.help_fixed",  # no Remove sentence where nothing can be removed
    }


@needs_node
def test_an_environment_that_runs_with_the_app_gives_its_own_reason_for_no_remove_buttons():
    script = (
        SETUP
        + """
    ml = { kind: "server", python: "", extras: [{ id: "ml", families: [] }], can_install: true };
    const { page } = await load();
    const filled = [page.querySelector('[data-storage-block="components"] p.muted').textContent,
      page.querySelector("[data-env-note]").textContent];
    page.remove();
    ml = { kind: "server", python: "", extras: [], can_install: true };
    const empty = await load();
    return [...filled, empty.page.querySelector("[data-env-note]").textContent];
    """
    )
    assert dom_run(MODULE, script) == [
        # the note of the environment gives the reason, the help does not repeat it
        "ui.components.help_fixed",
        "ui.components.env.note.server_filled",
        "ui.components.env.note.server",
    ]


@needs_node
def test_a_managed_environment_names_the_components_a_canceled_rebuild_left_out():
    script = (
        SETUP
        + """
    ml = { kind: "managed", python: "3", extras: [], pending: ["ml"] };
    const { env } = await load();
    const note = env.querySelector("[data-env-pending]");
    ml = { kind: "managed", python: "3", extras: [], pending: [] };
    const none = await load();
    return [note.textContent, none.env.querySelector("[data-env-pending]")];
    """
    )
    assert dom_run(MODULE, script) == ["ui.components.env.pending", None]


@needs_node
def test_each_component_row_names_the_families_that_use_it_sorted_by_name_and_unknown_extras_show_their_id():
    script = (
        SETUP
        + """
    ml = { kind: "managed", python: "3", extras: [
      { id: "sam", families: ["f1", "f2"] }, { id: "custom", families: [] },
      { id: "onnx", families: ["f1", "f2", "f3", "f4", "f5"] }] };
    families = ["f1", "f2", "f3", "f4", "f5"].map((id, i) => ({ id, name: { en: `Net ${i + 1}` },
      group: "detection" }));
    const { page } = await load();
    const spans = (row) => [...row.querySelectorAll(".storage-name > span")].map((s) => s.textContent);
    return rows(page).map((row) => [row.dataset.extra, spans(row).slice(0, 2)]);
    """
    )
    found = dom_run(MODULE, script)
    assert found == [  # sorted by the name shown
        ["custom", ["custom", "ui.components.nobody"]],
        ["onnx", ["ui.components.name.onnx", "ui.components.used_by_more"]],
        ["sam", ["ui.components.name.sam", "ui.components.used_by"]],
    ]


@needs_node
def test_only_a_removable_component_has_remove_and_one_sharing_its_packages_says_it_stays():
    script = (
        SETUP
        + """
    ml = { kind: "managed", python: "3", extras: [
      { id: "ml", families: ["f1"], removable: false, shared_with: ["mobilesam"] },
      { id: "mobilesam", families: ["f2"], removable: true, shared_with: [] }] };
    const { page } = await load();
    return rows(page).map((row) => [row.dataset.extra,
      row.querySelector('[data-component="remove"]') !== null,
      row.querySelector("[data-component-shared]")?.textContent ?? null,
      [...row.querySelectorAll("details p")].some((p) => p.textContent === "ui.components.shared_names")]);
    """
    )
    assert dom_run(MODULE, script) == [
        ["ml", False, "ui.components.shared", True],  # the names go to the details, not into a removal order
        ["mobilesam", True, None, False],
    ]


@needs_node
def test_the_details_of_a_component_group_its_families_by_what_they_do():
    script = (
        SETUP
        + """
    const { page } = await load();
    const details = rows(page)[1].querySelector("details");
    return [...details.querySelectorAll("p")].slice(1).map((p) => p.textContent);
    """
    )
    found = dom_run(MODULE, script)
    assert found == [
        "ui.components.kind.detection: Alpha Net",
        "ui.components.kind.segmentation: Beta Net",
    ]


@needs_node
def test_no_components_shows_the_empty_text_and_no_search():
    script = (
        SETUP
        + """
    ml = { kind: "managed", python: "3", extras: [] };
    const { page } = await load();
    return {
      empty: page.querySelector('[data-storage-block="components"] .storage-empty').textContent,
      search: page.querySelector("[data-component-search]"), rows: rows(page).length,
    };
    """
    )
    assert dom_run(MODULE, script) == {"empty": "ui.components.empty", "search": None, "rows": 0}


@needs_node
def test_a_short_list_has_no_search_and_a_long_one_does():
    script = (
        SETUP
        + """
    const few = await load();
    ml = { kind: "managed", python: "3", extras: ["a", "b", "c", "d"].map((id) => ({ id, families: [] })) };
    const many = await load();
    return [few.page.querySelector("[data-component-search]") !== null,
      many.page.querySelector("[data-component-search]") !== null];
    """
    )
    assert dom_run(MODULE, script) == [False, True]


@needs_node
def test_searching_filters_the_rows_by_extra_or_family_name_and_says_when_nothing_matches():
    script = (
        SETUP
        + """
    ml = { kind: "managed", python: "3", extras: [
      { id: "ml", families: ["f1"] }, { id: "owl", families: ["f2"] }, { id: "onnx", families: [] },
        { id: "sam", families: [] }] };
    const { page } = await load();
    const noMatch = () => page.querySelector('p[role="status"].storage-empty').hidden;
    typeSearch(page, "OWL");
    const byExtra = visible(page);
    typeSearch(page, "alpha");
    const byFamily = visible(page);
    typeSearch(page, "zzz");
    const none = { rows: visible(page), message: !noMatch() };
    typeSearch(page, "");
    return { byExtra, byFamily, none, all: visible(page).length, messageHidden: noMatch() };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "byExtra": ["owl"],
        "byFamily": ["ml"],
        "none": {"rows": [], "message": True},
        "all": 4,
        "messageHidden": True,
    }


@needs_node
def test_rebuilding_asks_first_and_cancelling_the_question_sends_nothing():
    script = (
        SETUP
        + """
    const { env } = await load();
    env.querySelector('[data-env="rebuild"]').click();
    await tick();
    const title = dialog().querySelector(".dialog-title").textContent;
    const facts = dialog().querySelectorAll(".learn-consent-facts li").length;
    dialog().querySelector(".dialog-foot .btn-secondary").click();
    await tick();
    return { title, facts, posts: calls.filter((c) => c.method !== "GET").length, reloads: reloads.length };
    """
    )
    assert dom_run(MODULE, script) == {
        "title": "ui.components.env.rebuild.title",
        "facts": 1,  # a rebuild installs the components again: no line about installing them later
        "posts": 0,
        "reloads": 0,
    }


@needs_node
def test_confirming_a_rebuild_sends_the_consent_follows_the_job_and_reloads_when_it_is_done():
    script = (
        SETUP
        + """
    const { env } = await load();
    env.querySelector('[data-env="rebuild"]').click();
    await tick();
    dialog().querySelector(".btn-danger").click();
    for (let i = 0; i < 6; i += 1) await tick();
    return {
      request: calls.find((c) => c.method === "POST"), reloads: reloads.length,
      toast: region.querySelectorAll(".toast-success").length,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "request": {"path": "/api/envs/ml/rebuild", "method": "POST", "body": {"consent": True}},
        "reloads": 1,
        "toast": 1,
    }


@needs_node
def test_deleting_the_environment_uses_the_delete_method_and_a_failed_job_shows_its_error():
    script = (
        SETUP
        + """
    job = () => ({ id: "e1", state: "failed", error_code: "unknown", error_params: {} });
    const { env } = await load();
    env.querySelector('[data-env="delete"]').click();
    await tick();
    dialog().querySelector(".btn-danger").click();
    for (let i = 0; i < 6; i += 1) await tick();
    return {
      request: calls.find((c) => c.method === "DELETE"), reloads: reloads.length,
      status: env.querySelector(".install-status").textContent,
      enabled: [...env.querySelectorAll("[data-env]")].map((b) => !b.disabled),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["request"] == {"path": "/api/envs/ml", "method": "DELETE", "body": {"consent": True}}
    assert found["reloads"] == 0 and found["status"] == "error.unknown" and found["enabled"] == [True, True]


@needs_node
def test_a_rebuild_that_was_already_running_is_followed_when_the_page_opens():
    script = (
        SETUP
        + """
    jobs = [{ id: "e9", kind: "ml_env_rebuild", state: "running" }];
    job = () => ({ id: "e9", state: "done" });
    await load();
    for (let i = 0; i < 6; i += 1) await tick();
    return { polled: calls.some((c) => c.path === "/api/jobs/e9"), reloads: reloads.length };
    """
    )
    assert dom_run(MODULE, script) == {"polled": True, "reloads": 1}


@needs_node
def test_while_the_environment_changes_the_rows_are_off_with_the_reason_and_cancel_shows():
    script = (
        SETUP
        + """
    ml = { ...ml, extras: [{ id: "ml", families: ["f1"], removable: true, shared_with: [] }] };
    families = [...families,
      { id: "f3", name: { en: "Gamma" }, extra: "sam", status: "needs_extra", can_install: true }];
    jobs = [{ id: "e9", kind: "ml_env_rebuild", state: "running" }];
    let state = "running";
    job = (path) => {
      state = path.endsWith("/cancel") ? "cancelled" : state;
      return { id: "e9", state };
    };
    const { env, page } = await load();
    for (let i = 0; i < 6; i += 1) await tick();
    const rowButtons = () => [...page.querySelectorAll("[data-component], .install-box > button")]
      .filter((b) => !b.hasAttribute("data-cancel-job"));
    const cancel = env.querySelector("[data-cancel-job]");
    const during = { off: rowButtons().map((b) => [b.disabled, b.title]), cancel: !cancel.hidden };
    cancel.click();
    for (let i = 0; i < 80 && !cancel.hidden; i += 1) await new Promise((done) => setTimeout(done, 25));
    const status = env.querySelector(".install-status").textContent;
    return { during, after: rowButtons().map((b) => b.disabled), status };
    """
    )
    found = dom_run(MODULE, script)
    assert found["during"] == {
        "off": [[True, "ui.components.env_busy"], [True, "ui.components.env_busy"]],
        "cancel": True,
    }
    assert found["after"] == [False, False] and found["status"] == "ui.components.env.cancelled"


@needs_node
def test_when_the_environment_cannot_be_read_one_error_line_replaces_the_blocks():
    script = (
        SETUP
        + """
    ml = null;
    globalThis.fetch = async () => ({
      status: 500, ok: false, headers: { get: () => null },
      json: async () => ({ code: "unknown", params: {}, detail: "Cannot read the environment" }),
    });
    const sections = await mod.componentSections({ reload() {}, signal: new AbortController().signal });
    return sections.map((node) => [node.className, node.getAttribute("role"), node.textContent]);
    """
    )
    assert dom_run(MODULE, script) == [["field-error", "alert", "Cannot read the environment"]]
