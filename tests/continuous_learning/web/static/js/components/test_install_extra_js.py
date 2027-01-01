# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "install-extra.js")

PAGE = """
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const requests = [];
let route = () => ({ status: 200, data: {} });
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  const body = init.body ? JSON.parse(init.body) : null;
  const method = init.method ?? "GET";
  requests.push({ method, path, body });
  const { status, data } = route(method, path, body);
  return { ok: status < 400, status, json: async () => data, headers: new Headers() };
};
const settle = async () => { for (let i = 0; i < 12; i += 1) await tick(); };
const family = (over = {}) => ({ id: "fam", extra: "extra-a", name: { en: "Fam" }, missing: ["pkg"], can_install: true, ...over });
const footButtons = () => document.querySelectorAll(".dialog-foot button");
const accept = () => footButtons().at(-1).click();
const dismiss = () => footButtons()[0].click();
const posts = () => requests.filter((r) => r.method === "POST").map((r) => `${r.path}`);
const jobsRoute = (done) => (method, path) => {
  if (path === "/api/envs") return { status: 200, data: { ml: { kind: "venv", can_install: true } } };
  if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
  if (path === "/api/ml/install") return { status: 200, data: { id: "j1" } };
  if (path === "/api/jobs/j1") return { status: 200, data: done };
  return { status: 200, data: {} };
};
"""


@needs_node
def test_a_family_the_application_cannot_install_shows_the_manual_note_and_no_button():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const box = mod.createInstallBox({ family: family({ can_install: false }), onInstalled: () => {} });
        await settle();
        return { button: box.querySelector("button"), note: box.querySelector(".install-manual").textContent, requests: requests.length };
        """,
    )
    assert shown == {"button": None, "note": "ui.models.install.manual", "requests": 0}


@needs_node
def test_installing_asks_for_consent_queues_the_job_and_tells_the_page_when_it_is_done():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = jobsRoute({ id: "j1", state: "done" });
        let installed = 0;
        const box = mod.createInstallBox({ family: family(), onInstalled: () => { installed += 1; } });
        await settle();
        box.querySelector("button").click();
        await settle();
        const asked = { title: document.querySelector(".dialog-title").textContent, items: document.querySelectorAll("li").length };
        accept();
        await settle();
        return { asked, posts: posts(), body: requests.find((r) => r.path === "/api/ml/install").body, installed,
          status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown["asked"] == {"title": "ui.models.install.title", "items": 2}
    assert shown["posts"] == ["/api/ml/install"] and shown["body"] == {"family": "fam", "consent": True}
    assert shown["installed"] == 1 and shown["status"] == "ui.models.install.done"


@needs_node
def test_closing_the_consent_dialog_installs_nothing_and_leaves_the_button_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = jobsRoute({ id: "j1", state: "done" });
        const box = mod.createInstallBox({ family: family(), onInstalled: () => {} });
        await settle();
        box.querySelector("button").click();
        await settle();
        dismiss();
        await settle();
        return { posts: posts(), disabled: box.querySelector("button").disabled };
        """,
    )
    assert shown == {"posts": [], "disabled": False}


@needs_node
def test_a_server_python_that_cannot_take_packages_makes_the_environment_first_then_installs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "server", can_install: false } } };
          if (path === "/api/envs/ml/create") return { status: 200, data: { id: "env1" } };
          if (path === "/api/ml/install") return { status: 200, data: { id: "j1" } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          return { status: 200, data: { state: "done" } };
        };
        let installed = 0;
        const box = mod.createInstallBox({ family: family(), onInstalled: () => { installed += 1; } });
        await settle();
        box.querySelector("button").click();
        await settle();
        const items = document.querySelectorAll("li").length;
        accept();
        await settle();
        return { items, posts: posts(), installed };
        """,
    )
    assert shown == {"items": 3, "posts": ["/api/envs/ml/create", "/api/ml/install"], "installed": 1}


@needs_node
def test_the_server_python_makes_the_app_environment_first_only_while_it_has_no_component():
    shown = dom_run(
        MODULE,
        """
        const server = (over) => ({ ml: { kind: "server", can_install: true, extras: [], ...over } });
        return [
          mod.needsEnv(server({})),
          mod.needsEnv(server({ can_install: false, extras: [{ id: "ml" }] })),
          mod.needsEnv(server({ extras: [{ id: "ml" }] })),
          mod.needsEnv({ ml: { kind: "managed", can_install: true, extras: [] } }),
          mod.needsEnv(null),
        ];
        """,
    )
    assert shown == [True, True, False, False, False]


@needs_node
def test_a_failed_job_writes_its_reason_and_turns_the_button_back_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = jobsRoute({ id: "j1", state: "failed", error_code: "boom" });
        let installed = 0;
        const box = mod.createInstallBox({ family: family(), onInstalled: () => { installed += 1; } });
        await settle();
        box.querySelector("button").click();
        await settle();
        accept();
        await settle();
        return { installed, disabled: box.querySelector("button").disabled, status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown == {"installed": 0, "disabled": False, "status": "error.unknown"}


@needs_node
def test_when_the_application_cannot_install_the_refusal_swaps_the_button_for_the_manual_note():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "venv", can_install: true } } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          return { status: 409, data: { code: "extra_install_unavailable" } };
        };
        const box = mod.createInstallBox({ family: family(), onInstalled: () => {} });
        await settle();
        box.querySelector("button").click();
        await settle();
        accept();
        await settle();
        return { button: box.querySelector("button"), manual: box.querySelector(".install-manual") !== null };
        """,
    )
    assert shown == {"button": None, "manual": True}


@needs_node
def test_an_installation_already_running_when_the_page_opens_is_followed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [
            { id: "other", kind: "ml_install_extra", params: { extra: "extra-b" }, state: "running" },
            { id: "jx", kind: "ml_install_extra", params: { extra: "extra-a" }, state: "running" } ] } };
          return { status: 200, data: { id: "jx", state: "done" } };
        };
        let installed = 0;
        const box = mod.createInstallBox({ family: family(), onInstalled: () => { installed += 1; } });
        const early = box.querySelector("button").disabled;
        await settle();
        return { early, installed, polled: requests.some((r) => r.path === "/api/jobs/jx"), other: requests.some((r) => r.path === "/api/jobs/other") };
        """,
    )
    assert shown == {"early": False, "installed": 1, "polled": True, "other": False}


def _remove_page(extra_route: str) -> str:
    return (
        PAGE
        + """
const impact = { versions: 2, current: 1, projects: ["Alpha"] };
const status = document.createElement("span");
let removed = 0;
const remover = () => mod.createRemover({ extra: "extra-a", name: "Fam", families: [family()], status, onRemoved: () => { removed += 1; } });
route = (method, path, body) => {
  if (path === "/api/ml/uninstall" && body.consent === false) return { status: 409, data: { code: "uninstall_consent_required", params: impact } };
  if (path === "/api/ml/uninstall") return { status: 200, data: { id: "r1" } };
  if (path === "/api/jobs/r1") return { status: 200, data: { id: "r1", state: "done" } };
  return { status: 200, data: { jobs: [] } };
};
"""
        + extra_route
    )


@needs_node
def test_removing_names_what_stops_working_and_needs_the_extra_check_for_current_versions():
    shown = dom_run(
        MODULE,
        _remove_page("")
        + """
        const { remove } = remover();
        const pending = remove();
        await settle();
        const items = document.querySelectorAll(".learn-consent-facts li").length;
        accept();
        await settle();
        const needed = { help: document.querySelector("#remove-current-help").textContent, open: document.querySelector("dialog") !== null,
          posts: posts().length };
        document.querySelector("#remove-current").checked = true;
        accept();
        await pending;
        await settle();
        const sent = requests.filter((r) => r.path === "/api/ml/uninstall").map((r) => r.body);
        return { items, needed, sent, removed, status: status.textContent, toast: region.querySelectorAll(".toast-message").length };
        """,
    )
    assert shown["items"] == 4
    assert shown["needed"] == {"help": "ui.models.remove.current_needed", "open": True, "posts": 1}
    assert shown["sent"] == [
        {"extra": "extra-a", "consent": False, "force": False},
        {"extra": "extra-a", "consent": True, "force": True},
    ]
    assert shown["removed"] == 1 and shown["status"] == "" and shown["toast"] == 1


@needs_node
def test_closing_the_removal_dialog_removes_nothing_and_another_answer_is_written_as_the_status():
    shown = dom_run(
        MODULE,
        _remove_page("")
        + """
        const { remove } = remover();
        const pending = remove();
        await settle();
        dismiss();
        await pending;
        const afterClose = { sent: requests.filter((r) => r.path === "/api/ml/uninstall").length, removed };
        route = () => ({ status: 500, data: { code: "boom" } });
        await remove();
        return { afterClose, status: status.textContent };
        """,
    )
    assert shown == {"afterClose": {"sent": 1, "removed": 0}, "status": "error.unknown"}


@needs_node
def test_the_remove_button_is_named_and_follows_a_removal_already_running():
    shown = dom_run(
        MODULE,
        _remove_page("")
        + """
        route = (method, path) => (path.startsWith("/api/jobs?")
          ? { status: 200, data: { jobs: [{ id: "r1", kind: "ml_uninstall_extra", params: { extra: "extra-a" }, state: "running" }] } }
          : { status: 200, data: { id: "r1", state: "done" } });
        let gone = 0;
        const box = mod.createRemoveButton({ family: family({ can_remove: true }), families: [family()], onRemoved: () => { gone += 1; } });
        await settle();
        return { label: box.querySelector(".remove-extra").getAttribute("aria-label"), item: box.querySelector(".remove-extra span").textContent,
          gone, status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown == {
        "label": "ui.models.remove.named",
        "item": "ui.models.remove.button",
        "gone": 1,
        "status": "",
    }


@needs_node
def test_a_component_removal_speaks_of_the_component_turns_its_button_off_and_can_be_cancelled():
    shown = dom_run(
        MODULE,
        _remove_page("")
        + """
        impact.current = 0;
        let state = "running";
        route = (method, path, body) => {
          if (path === "/api/ml/uninstall" && body.consent === false) return { status: 409, data: { code: "uninstall_consent_required", params: impact } };
          if (path === "/api/ml/uninstall") return { status: 200, data: { id: "r1" } };
          if (path === "/api/jobs/r1/cancel") { state = "cancelled"; return { status: 200, data: {} }; }
          if (path === "/api/jobs/r1") return { status: 200, data: { id: "r1", state } };
          return { status: 200, data: { jobs: [] } };
        };
        const button = document.createElement("button");
        const r = mod.createRemover({ extra: "ml", name: "Image", families: [family({ extra: "ml" })], status, onRemoved: () => {}, component: true });
        r.bind(button);
        const pending = r.remove();
        await settle();
        const body = document.querySelector("dialog .form > p").textContent;
        const items = [...document.querySelectorAll(".learn-consent-facts li")].map((li) => li.textContent);
        accept();
        await settle();
        const during = { disabled: button.disabled, cancel: !r.cancel.hidden };
        r.cancel.click();
        await pending;
        return { body, items, during, after: { disabled: button.disabled, cancel: !r.cancel.hidden }, status: status.textContent,
          cancelled: posts().includes("/api/jobs/r1/cancel") };
        """,
    )
    assert shown["body"] == "ui.components.remove.body"
    assert shown["items"][1:2] == ["ui.components.remove.curation"]
    assert shown["items"][-1] == "ui.components.remove.again"
    assert shown["during"] == {"disabled": True, "cancel": True}
    assert shown["after"] == {"disabled": False, "cancel": False}
    assert shown["status"] == "ui.models.remove.cancelled" and shown["cancelled"] is True


@needs_node
def test_an_install_shows_cancel_while_it_runs_and_ends_canceled():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let state = "running";
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "managed", can_install: true, extras: [] } } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          if (path === "/api/ml/install") return { status: 200, data: { id: "j1" } };
          if (path === "/api/jobs/j1/cancel") { state = "cancelled"; return { status: 200, data: {} }; }
          if (path === "/api/jobs/j1") return { status: 200, data: { id: "j1", state } };
          return { status: 200, data: {} };
        };
        const box = mod.createInstallBox({ family: family(), onInstalled: () => {} });
        await settle();
        const cancel = box.querySelector("[data-cancel-job]");
        const before = cancel.hidden;
        box.querySelector("button").click();
        await settle();
        accept();
        await settle();
        const during = !cancel.hidden;
        cancel.click();
        for (let i = 0; i < 80 && state === "cancelled" && !cancel.hidden; i += 1) await new Promise((done) => setTimeout(done, 25));
        return { before, during, after: cancel.hidden, status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown == {"before": True, "during": True, "after": True, "status": "ui.models.install.cancelled"}


@needs_node
def test_an_install_from_a_component_row_speaks_of_the_component_its_families_and_licences():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = jobsRoute({ id: "j1", state: "done" });
        const component = { name: "Image models", licences: ["Apache-2.0", "BSD-3-Clause"], families: ["A", "B", "C", "D", "E"] };
        const box = mod.createInstallBox({ family: family(), onInstalled: () => {}, component });
        await settle();
        const label = box.querySelector("button").getAttribute("aria-label");
        box.querySelector("button").click();
        await settle();
        const title = document.querySelector(".dialog-title").textContent;
        const body = document.querySelector("dialog .form > p").textContent;
        const items = [...document.querySelectorAll(".learn-consent-facts li")].map((li) => li.textContent);
        dismiss();
        await settle();
        const plain = mod.createInstallBox({ family: family(), onInstalled: () => {} });
        return { label, title, body, items, plain: plain.querySelector("button").getAttribute("aria-label") };
        """,
    )
    assert shown == {
        "label": "ui.components.install_aria",
        "title": "ui.components.install.title",
        "body": "ui.components.install.body",
        "items": [
            "ui.components.install.families_more",
            "ui.components.install.licence",
            "ui.models.install.job",
        ],
        "plain": "ui.components.install_aria",
    }


@needs_node
def test_a_standalone_extra_writes_its_consent_in_the_box_makes_the_environment_first_then_installs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "server", can_install: false, components: [{ id: "video", licences: ["Apache-2.0"] }] } } };
          if (path === "/api/envs/ml/create") return { status: 200, data: { id: "env1" } };
          if (path === "/api/ml/install-extra") return { status: 200, data: { id: "j1" } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          return { status: 200, data: { state: "done" } };
        };
        let installed = 0;
        const box = mod.createExtraInstall({ extra: "video", label: "Go", onInstalled: () => { installed += 1; } });
        const before = box.querySelector("button").disabled;
        await settle();
        const facts = [...box.querySelectorAll("li")].map((li) => li.textContent);
        box.querySelector("button").click();
        await settle();
        return { before, facts, label: box.querySelector("button").textContent, dialogs: document.querySelectorAll("dialog").length,
          posts: posts(), body: requests.find((r) => r.path === "/api/ml/install-extra").body, installed,
          status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown["before"] is True  # on only once the facts the person agrees to are shown
    assert shown["facts"] == [
        "ui.models.install.env",
        "ui.components.install.extra_licence",
        "ui.models.install.job",
    ]
    assert shown["label"] == "Go" and shown["dialogs"] == 0  # pressing the button is the consent
    assert shown["posts"] == ["/api/envs/ml/create", "/api/ml/install-extra"]
    assert shown["body"] == {"extra": "video", "consent": True}
    assert shown["installed"] == 1 and shown["status"] == "ui.components.install.done"


@needs_node
def test_a_standalone_extra_gives_the_shared_failure_text_and_the_manual_note_when_refused():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        let refuse = false;
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "venv", can_install: true } } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          if (path === "/api/ml/install-extra") return refuse ? { status: 409, data: { code: "extra_install_unavailable" } } : { status: 200, data: { id: "j1" } };
          return { status: 200, data: { id: "j1", state: "cancelled" } };
        };
        const box = mod.createExtraInstall({ extra: "umap", onInstalled: () => {} });
        await settle();
        box.querySelector("button").click();
        await settle();
        const canceled = { status: box.querySelector(".install-status").textContent, disabled: box.querySelector("button").disabled, cancel: box.querySelector("[data-cancel-job]") !== null };
        refuse = true;
        box.querySelector("button").click();
        await settle();
        return { canceled, button: box.querySelector("button:not([data-cancel-job])"), manual: box.querySelector(".install-manual") !== null };
        """,
    )
    assert shown["canceled"] == {"status": "ui.models.install.cancelled", "disabled": False, "cancel": True}
    assert shown["button"] is None and shown["manual"] is True


@needs_node
def test_a_standalone_extra_whose_job_failed_writes_the_reason_and_turns_its_button_back_on():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "venv", can_install: true } } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [] } };
          if (path === "/api/ml/install-extra") return { status: 200, data: { id: "j1" } };
          return { status: 200, data: { id: "j1", state: "failed", error_code: "boom" } };
        };
        let installed = 0;
        const box = mod.createExtraInstall({ extra: "video", onInstalled: () => { installed += 1; } });
        await settle();
        box.querySelector("button").click();
        await settle();
        return { installed, disabled: box.querySelector("button").disabled, status: box.querySelector(".install-status").textContent };
        """,
    )
    assert shown == {"installed": 0, "disabled": False, "status": "error.unknown"}


@needs_node
def test_a_standalone_extra_already_installing_when_the_box_opens_is_followed_and_keeps_its_button_off():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        route = (method, path) => {
          if (path === "/api/envs") return { status: 200, data: { ml: { kind: "venv", can_install: true } } };
          if (path.startsWith("/api/jobs?")) return { status: 200, data: { jobs: [
            { id: "jv", kind: "ml_install_extra", params: { extra: "video" }, state: "running" } ] } };
          return { status: 200, data: { id: "jv", state: "running" } };
        };
        const box = mod.createExtraInstall({ extra: "video", onInstalled: () => {} });
        await settle();
        return { disabled: box.querySelector("button").disabled, polled: requests.some((r) => r.path === "/api/jobs/jv"),
          cancel: box.querySelector("[data-cancel-job]").hidden, posts: posts() };
        """,
    )
    assert shown == {"disabled": True, "polled": True, "cancel": False, "posts": []}
