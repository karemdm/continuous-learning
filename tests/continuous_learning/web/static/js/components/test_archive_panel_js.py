from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "archive-panel.js")

SETUP = """
globalThis.location = { hash: "" };
const calls = [];
let jobs = [];
let detail = () => ({});
globalThis.fetch = async (path, init = {}) => {
  calls.push({ path, method: init.method ?? "GET" });
  const out = path.startsWith("/api/jobs?") ? { jobs } : detail(path, init);
  const status = out?.status ?? 200;
  return { status, ok: status < 400, headers: { get: () => null }, json: async () => out?.body ?? out };
};
const imported = {
  id: "j1", kind: "import_project", state: "done", params: { images: true },
  result: { project: "p2", name: "Pets", restored: { images: 3 }, skipped: {} },
};
const running = (kind = "export_project") => ({
  id: "j2", kind, state: "running", params: { file: "pets.zip" }, progress: { done: 1, total: 4 },
});
const refreshed = [];
const mount = async () => {
  const root = document.createElement("main");
  const slot = document.createElement("div");
  slot.id = "archive-slot";
  const button = document.createElement("button");
  button.id = "import-archive";
  root.append(slot, button);
  document.body.append(root);
  const panel = mod.mountArchive(root, async (id) => { refreshed.push(id); });
  await tick();
  await tick();
  return { root, panel, card: () => slot.querySelector(".archive-card"), button };
};
const dialog = () => document.body.querySelector("dialog");
"""


@needs_node
def test_with_no_archive_job_the_card_stays_hidden():
    script = (
        SETUP
        + """
    const page = await mount();
    return { hidden: page.card().hidden, kids: page.card().childNodes.length };
    """
    )
    assert dom_run(MODULE, script) == {"hidden": True, "kids": 0}


@needs_node
def test_the_last_finished_job_is_taken_back_on_arrival_and_its_open_button_goes_to_the_project():
    script = (
        SETUP
        + """
    jobs = [imported];
    const page = await mount();
    const title = page.card().querySelector(".archive-title").textContent;
    page.card().querySelector(".btn-primary").click();
    return { hidden: page.card().hidden, title, hash: location.hash, refreshed };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "hidden": False,
        "title": "ui.archive.card.imported",
        "hash": "#/p/p2/overview",
        "refreshed": [],
    }


@needs_node
def test_hiding_a_finished_job_remembers_it_so_the_next_visit_does_not_show_it_again():
    script = (
        SETUP
        + """
    jobs = [imported];
    const first = await mount();
    const buttons = [...first.card().querySelectorAll(".report-actions button")];
    buttons.at(-1).click();
    const afterHide = first.card().hidden;
    const second = await mount();
    return { afterHide, kept: localStorage.getItem("cl.archive_dismissed"), nextVisit: second.card().hidden };
    """
    )
    assert dom_run(MODULE, script) == {"afterHide": True, "kept": "j1", "nextVisit": True}


@needs_node
def test_an_import_under_another_name_says_why_in_its_title():
    script = (
        SETUP
        + """
    jobs = [{ ...imported, result: { ...imported.result, renamed: true } }];
    const page = await mount();
    return page.card().querySelector(".archive-title").textContent;
    """
    )
    assert dom_run(MODULE, script) == "ui.archive.card.imported_renamed"


@needs_node
def test_a_job_that_still_runs_is_followed_until_the_import_ends_and_the_list_is_read_again():
    script = (
        SETUP
        + """
    jobs = [running("import_project")];
    detail = () => ({ ...imported, id: "j2" });
    const page = await mount();
    await tick();
    return {
      polled: calls.filter((c) => c.path === "/api/jobs/j2").length > 0, refreshed,
      title: page.card().querySelector(".archive-title")?.textContent,
    };
    """
    )
    assert dom_run(MODULE, script) == {
        "polled": True,
        "refreshed": ["p2"],
        "title": "ui.archive.card.imported",
    }


@needs_node
def test_an_ended_export_does_not_read_the_list_again():
    script = (
        SETUP
        + """
    jobs = [running("export_project")];
    detail = () => ({ id: "j2", kind: "export_project", state: "done", params: { file: "pets.zip" },
      result: { file: "pets.zip", counts: {}, skipped: {} } });
    const page = await mount();
    await tick();
    return { refreshed, title: page.card().querySelector(".archive-title")?.textContent };
    """
    )
    assert dom_run(MODULE, script) == {"refreshed": [], "title": "ui.archive.card.exported"}


@needs_node
def test_a_job_the_server_no_longer_knows_clears_the_card():
    script = (
        SETUP
        + """
    jobs = [running()];
    detail = () => ({ status: 404, body: { code: "job_not_found", params: {} } });
    const page = await mount();
    await tick();
    return { hidden: page.card().hidden, refreshed };
    """
    )
    assert dom_run(MODULE, script) == {"hidden": True, "refreshed": []}


@needs_node
def test_cancelling_a_running_job_asks_the_server_and_says_so_in_the_card():
    script = (
        SETUP
        + """
    jobs = [running()];
    const asked = (init) => (init.method === "POST" ? { cancel_requested: true } : {});
    detail = (path, init) => ({ ...running(), ...asked(init) });
    const page = await mount();
    page.card().querySelector("button").click();
    await tick();
    return {
      cancel: calls.find((c) => c.method === "POST"),
        title: page.card().querySelector(".import-title").textContent,
      disabled: page.card().querySelector("button").disabled,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "cancel": {"path": "/api/jobs/j2/cancel", "method": "POST"},
        "title": "ui.archive.card.cancelling",
        "disabled": True,
    }


@needs_node
def test_the_import_button_and_the_export_method_open_their_dialogs():
    script = (
        SETUP
        + """
    const page = await mount();
    page.button.click();
    const opened = dialog().querySelector(".dialog-title").textContent;
    page.panel.exportProject({ id: "p1", name: "Pets" });
    return { opened, exported: dialog().querySelector(".dialog-title").textContent,
      dialogs: document.body.querySelectorAll("dialog").length };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"opened": "ui.archive.import.title", "exported": "ui.archive.export.title", "dialogs": 1}


@needs_node
def test_the_end_of_a_job_is_said_once_so_the_next_visit_does_not_show_it_again():
    script = (
        SETUP
        + """
    jobs = [imported];
    const first = await mount();
    const shown = first.card().hidden;
    const second = await mount();
    return { shown, kept: localStorage.getItem("cl.archive_dismissed"), nextVisit: second.card().hidden };
    """
    )
    assert dom_run(MODULE, script) == {"shown": False, "kept": "j1", "nextVisit": True}


@needs_node
def test_the_card_of_an_import_goes_away_once_its_project_is_no_longer_listed():
    script = (
        SETUP
        + """
    jobs = [imported];
    const page = await mount();
    page.panel.keepProjects(["p1", "p2"]);
    const listed = page.card().hidden;
    page.panel.keepProjects(["p1"]);  // the imported project was deleted
    return { listed, deleted: page.card().hidden };
    """
    )
    assert dom_run(MODULE, script) == {"listed": False, "deleted": True}
