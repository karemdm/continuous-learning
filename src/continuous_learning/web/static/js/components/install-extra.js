/**
 * The install box of a family that is not installed (`needs_extra`): an "Install" button that asks for consent and
 * runs the installation as a job in the ML environment, with its progress; when the application cannot do it, the
 * exact command to run by hand. When the application manages no ML environment yet and the Python of the server
 * cannot receive packages or has no component yet, the same consent also covers making that environment first
 * (`ml_env_create`), so what the app installs it can also remove. When the job ends
 * the caller draws the page again, so the family can be chosen without restarting.
 *
 * A standalone extra (`video`, `onnx`, `umap`: a feature of its own, not a family) has the same flow in a box that
 * lives inside another dialog or page (`createExtraInstall`): its consent facts are written in the box, so pressing its
 * button is the consent, and it also makes the environment first, shows the progress and Cancel, the shared failure
 * texts and the manual note when the application cannot install.
 *
 * An installed family whose extra the application installed has a Remove button: the confirmation says
 * which families stop working and which versions of which projects use them (labels, versions and images are kept),
 * and asks for an extra check box when the current version of a type uses the extra.
 * @module components/install-extra
 */

import { api, codeText } from "../shell/api.js";
import { askDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { extraName, licenceName, localized } from "../shell/families.js";
import { formatList } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { cancelFollowedJob, pollJob } from "../shell/poll.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";

const INSTALL_JOB = "ml_install_extra";
const CREATE_JOB = "ml_env_create";
const REMOVE_JOB = "ml_uninstall_extra";
const ACTIVE_QUERY = "state=queued&state=running";  // a job still waiting or running, never the history
/** The step of an installation while pip collects and downloads. */
const DOWNLOAD_PHASE = "pip_download";
/** Families named in the consent of a component before "and N more". */
const SHOWN_FAMILIES = 3;
/** The components whose removal also stops the embeddings and the search by content of Curation. */
const CURATION_EXTRAS = ["ml", "openclip"];

/**
 * Tell whether the ML environment must be made before installing: the Python in use is the server's and either
 * cannot receive packages (not a venv with pip) or has no component yet. The app then installs into an environment
 * of its own, which it can also remove from; components already added to the server's environment outside the app
 * keep being installed there.
 * @param {Object|null} envs - the answer of `GET /api/envs`, or null when it could not be read.
 * @returns {boolean} true when the application should make its own ML environment first.
 */
export function needsEnv(envs) {
  return Boolean(envs?.ml) && envs.ml.kind === "server" && (!envs.ml.can_install || (envs.ml.extras ?? []).length === 0);
}

/**
 * Give the first lines of the consent of an installation: about the family, or about the component when the install
 * starts from a component row (its families and the licences of what it installs).
 * @param {Object} family - a family of the catalogue (`needs_extra`).
 * @param {Object|null} component - `{name, licences, families}` when the install starts from a component, else null.
 * @returns {{title: string, body: string, lines: Array<HTMLElement>}} the title, the question and the facts.
 */
function installWords(family, component) {
  if (!component) {
    return {
      title: t("ui.models.install.title", { name: localized(family.name) }),
      body: t("ui.models.install.body"),
      lines: [el("li", { text: t("ui.models.install.licence", { licence: licenceName(family.licence?.code) }) })],
    };
  }
  const names = component.families.slice(0, SHOWN_FAMILIES).join(", ");
  const more = component.families.length - SHOWN_FAMILIES;
  return {
    title: t("ui.components.install.title", { name: component.name }),
    body: t("ui.components.install.body"),
    lines: [
      el("li", { text: more > 0 ? t("ui.components.install.families_more", { names, count: more }) : t("ui.components.install.families", { names }) }),
      el("li", { text: t("ui.components.install.licence", { licences: formatList(component.licences) }) }),
    ],
  };
}

/**
 * Ask whether the additional components may be installed (the package names stay in the details).
 * @param {Object} family - a family of the catalogue (`needs_extra`).
 * @param {boolean} [makeEnv=false] - the application makes its own ML environment first; the consent says so.
 * @param {Object|null} [component=null] - `{name, licences, families}` when the install starts from a component row.
 * @returns {Promise<boolean>} true when the person agreed.
 */
function askInstall(family, makeEnv = false, component = null) {
  const words = installWords(family, component);
  return askDialog({
    title: words.title,
    body: el(
      "div",
      { class: "form" },
      el("p", { text: words.body }),
      el(
        "ul",
        { class: "learn-consent-facts" },
        makeEnv ? el("li", { text: t("ui.models.install.env") }) : null,
        ...words.lines,
        el("li", { text: t("ui.models.install.job") }),
      ),
      el("details", { class: "muted" }, el("summary", { text: t("ui.models.install.details") }), el("p", { text: t("ui.models.install.details_body", { missing: formatList(family.missing), extra: family.extra }) })),
    ),
    action: { label: t("ui.models.install.accept"), kind: "primary" },
  });
}

/**
 * Say how far an installation job is.
 * @param {Object} job - the job as the API gives it.
 * @returns {string} "Waiting for the other jobs..." while queued, else the step: "Downloading..." while pip collects,
 *   "Installing..." otherwise. No percent: pip does not say how much of the download is left.
 */
function installProgress(job) {
  if (job.state === "queued") {
    return t("ui.models.install.queued");
  }
  if (job.kind === CREATE_JOB) {
    return t("ui.models.install.preparing");
  }
  return job.progress?.phase === DOWNLOAD_PHASE ? t("ui.models.install.downloading") : t("ui.models.install.running");
}

/**
 * Make the Cancel button of a running job; it shows only while the job runs.
 * @param {Object} s - the state that holds the job id (`jobId`).
 * @returns {HTMLElement} the hidden button.
 */
function cancelButton(s) {
  return el("button", { type: "button", class: "btn btn-ghost btn-sm", "data-cancel-job": "", hidden: true, text: t("ui.activity.cancel"), onclick: () => cancelFollowedJob(s) });
}

/**
 * Show or hide the Cancel button while a job is followed.
 * @param {Object} s - the state (`cancel`, `jobId`).
 * @param {string|null} id - the job followed, or null when it ended.
 */
function showCancel(s, id) {
  s.jobId = id;
  s.cancel.hidden = id === null;
  s.cancel.disabled = false;
}

/**
 * The note that points to the install guide, for a family the application cannot install.
 * @returns {HTMLElement} the note.
 */
function manualNote() {
  return el("span", { class: "install-manual muted", text: t("ui.models.install.manual") });
}

/**
 * Follow a job until it ends, then draw the page again or say why it failed.
 * @param {Object} s - the state of the box: `{family, onInstalled, signal, button, status, box}`.
 * @param {string} id - the job id.
 * @param {Function} [then] - called instead of the end of the installation when the job is done (after making the environment).
 */
async function followInstall(s, id, then = null) {
  const { button, status, signal } = s;
  button.disabled = true;
  showCancel(s, id);
  const job = await pollJob(id, (update) => { status.textContent = installProgress(update); }, signal).catch(() => null);
  showCancel(s, null);
  if (job === null || signal.aborted) {
    return;
  }
  if (job.state === "done" && then) {
    await then();
    return;
  }
  if (job.state === "done") {
    status.textContent = t(s.family ? "ui.models.install.done" : "ui.components.install.done");
    s.onInstalled();
    return;
  }
  button.disabled = false;
  status.textContent = job.state === "failed" ? codeText(job.error_code ?? "unknown", job.error_params ?? {}) : t("ui.models.install.cancelled");
}

/**
 * Say why a request was refused; show the command when the application cannot install.
 * @param {Object} s - the state of the box.
 * @param {Object} error - the error of the request.
 */
function refusedInstall(s, error) {
  s.button.disabled = false;
  s.status.textContent = codeText(error.code ?? "unknown", error.params ?? {});
  if (["extra_install_unavailable", "ml_env_external"].includes(error.code)) {
    s.box.replaceChildren(manualNote(), s.status);
  }
}

/**
 * Give the extra a box installs: the one of its family, or the standalone extra.
 * @param {Object} s - the state of the box.
 * @returns {string} the extra.
 */
function extraOf(s) {
  return s.family ? s.family.extra : s.extra;
}

/**
 * Ask the server to install the extra: by its family, or by its name for a standalone extra.
 * @param {Object} s - the state of the box.
 * @returns {Promise<Object>} the queued job.
 */
function installRequest(s) {
  if (s.family) {
    return api("/api/ml/install", { method: "POST", body: { family: s.family.id, consent: true }, quiet: true });
  }
  return api("/api/ml/install-extra", { method: "POST", body: { extra: s.extra, consent: true }, quiet: true });
}

/**
 * Queue the installation of the extra and follow it.
 * @param {Object} s - the state of the box.
 */
async function install(s) {
  try {
    const job = await installRequest(s);
    await followInstall(s, job.id);
  } catch (error) {
    refusedInstall(s, error);
  }
}

/**
 * Ask for consent after a click on Install, then make the environment when it is needed and install.
 * @param {Object} s - the state of the box.
 */
async function onInstallClick(s) {
  const envs = await api("/api/envs", { quiet: true }).catch(() => null);
  const makeEnv = needsEnv(envs);
  if (!(await askInstall(s.family, makeEnv, s.component))) {
    return;
  }
  await startInstall(s, makeEnv);
}

/**
 * Install after the consent: make the environment first when it is needed.
 * @param {Object} s - the state of the box.
 * @param {boolean} makeEnv - the application makes its own ML environment first.
 */
async function startInstall(s, makeEnv) {
  s.button.disabled = true;
  s.status.textContent = "";
  if (!makeEnv) {
    await install(s);
    return;
  }
  try {
    const job = await api("/api/envs/ml/create", { method: "POST", body: { consent: true }, quiet: true });
    await followInstall(s, job.id, () => install(s));
  } catch (error) {
    refusedInstall(s, error);
  }
}

/**
 * Make the install box of a family.
 * @param {Object} options - how it works.
 * @param {Object} options.family - a family of the catalogue with `status` `needs_extra`.
 * @param {Function} options.onInstalled - called with no argument when the installation ended and the family is ready.
 * @param {AbortSignal} [options.signal] - stops following the job when the page is left.
 * @param {Object|null} [options.component=null] - `{name, licences, families}` when the box is on a component row: the
 *   consent and the button name then speak of the component (its families' names, the licences of what it installs).
 * @returns {HTMLElement} the box (a button, or a note pointing to the install guide when the application cannot install).
 */
export function createInstallBox({ family, onInstalled, signal = new AbortController().signal, component = null }) {
  const status = el("span", { class: "install-status", role: "status" });
  // the button names what it installs: the component of the row, or the one the family needs
  const label = t("ui.components.install_aria", { name: component ? component.name : extraName(family.extra) });
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-label": label, text: label });
  const s = { family, onInstalled, signal, button, status, jobId: null, component };
  s.cancel = cancelButton(s);
  const box = el("span", { class: "install-box" }, family.can_install ? button : manualNote(), status, family.can_install ? s.cancel : null);
  s.box = box;
  button.addEventListener("click", () => onInstallClick(s));
  if (family.can_install) {
    resumeInstall(s);
  }
  return box;
}

/**
 * Follow an installation of the extra that was already queued or running when the box was made.
 * @param {Object} s - the state of the box.
 */
function resumeInstall(s) {
  api(`/api/jobs?kind=${INSTALL_JOB}&${ACTIVE_QUERY}`, { quiet: true })
    .then((answer) => answer.jobs.find((job) => job.params.extra === extraOf(s)))
    .then((job) => (job && !s.signal.aborted ? followInstall(s, job.id) : undefined))
    .catch(() => undefined);
}

/**
 * Write the consent facts of a standalone extra (the environment made first when needed, the licences of what it
 * installs, the job) and turn its button on once they are known.
 * @param {Object} s - the state of the box (`extra`, `button`, `jobId`, `makeEnv`).
 * @param {HTMLElement} facts - the list of the facts.
 */
async function readExtraFacts(s, facts) {
  const envs = await api("/api/envs", { quiet: true }).catch(() => null);
  s.makeEnv = needsEnv(envs);
  const licences = envs?.ml?.components?.find((item) => item.id === s.extra)?.licences ?? [];
  const items = [
    s.makeEnv ? el("li", { text: t("ui.models.install.env") }) : null,
    licences.length > 0 ? el("li", { text: t("ui.components.install.extra_licence", { licences: formatList(licences) }) }) : null,
    el("li", { text: t("ui.models.install.job") }),
  ];
  facts.replaceChildren(...items.filter(Boolean));
  if (s.jobId === null) {
    s.button.disabled = false;
  }
}

/**
 * Make the install box of a standalone extra, for a dialog or a page that needs it: the facts the person agrees to,
 * the button (pressing it is the consent), the progress, Cancel and the failure text, as for a family.
 * @param {Object} options - how it works.
 * @param {string} options.extra - the standalone extra (`video`, `onnx`, `umap`).
 * @param {Function} options.onInstalled - called with no argument when the installation ended.
 * @param {AbortSignal} [options.signal] - stops following the job when the dialog or the page is left.
 * @param {string|null} [options.label=null] - the text of the button ("Install and export"); by default
 *   "Install <component>".
 * @returns {HTMLElement} the box.
 */
export function createExtraInstall({ extra, onInstalled, signal = new AbortController().signal, label = null }) {
  const status = el("span", { class: "install-status", role: "status" });
  const text = label ?? t("ui.components.install_aria", { name: extraName(extra) });
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", text, disabled: true });
  const facts = el("ul", { class: "learn-consent-facts" });
  const s = { family: null, extra, onInstalled, signal, button, status, jobId: null, component: null, makeEnv: false };
  s.cancel = cancelButton(s);
  s.box = el("span", { class: "install-box" }, button, status, s.cancel);
  button.addEventListener("click", () => startInstall(s, s.makeEnv));
  readExtraFacts(s, facts);
  resumeInstall(s);
  return el("div", { class: "install-extra form" }, facts, s.box);
}

/**
 * Take the answer of the Remove button: the current versions must be accepted first when there are any.
 * @param {{current: HTMLInputElement|null, help: HTMLElement}} s - the box of the current versions and its help.
 * @returns {{force: boolean}|false} the answer (`force` when the current versions were accepted too), or false
 *   while their box is not ticked.
 */
function agreeRemove(s) {
  if (s.current && !s.current.checked) {
    s.help.textContent = t("ui.models.remove.current_needed");
    s.current.focus();
    return false;
  }
  return { force: s.current !== null };
}

/**
 * Ask whether an extra may be removed, saying what stops working and what is kept.
 * @param {{name: string, extra: string, families: Array<Object>, component: boolean}} s - the remover: what the
 *   person sees (a family, or the name of the component), the extra (shown in the details only), the catalogue (the
 *   families that share the extra are named) and whether the removal starts from a component (its own wording).
 * @param {{versions: number, current: number, projects: Array<string>}} impact - the versions that use the extra.
 * @returns {Promise<{force: boolean}|null>} the answer (`force` when the current versions were accepted too), or null.
 */
function askRemove({ name, extra, families, component }, impact) {
  const users = families.filter((item) => item.extra === extra).map((item) => localized(item.name));
  const current = impact.current > 0 ? el("input", { type: "checkbox", id: "remove-current", "aria-describedby": "remove-current-help" }) : null;
  const help = el("p", { class: "muted", id: "remove-current-help", role: "status" });
  return askDialog({
    title: t("ui.models.remove.title", { name }),
    body: el(
      "div",
      { class: "form" },
      el("p", { text: component ? t("ui.components.remove.body", { name }) : t("ui.models.remove.body") }),
      el(
        "ul",
        { class: "learn-consent-facts" },
        el("li", { text: t("ui.models.remove.families", { names: formatList(users) }) }),
        component && CURATION_EXTRAS.includes(extra) ? el("li", { text: t("ui.components.remove.curation") }) : null,
        impact.versions > 0 ? el("li", { text: t("ui.models.remove.versions", { count: impact.versions, projects: formatList(impact.projects) }) }) : null,
        el("li", { text: t("ui.models.remove.kept") }),
        el("li", { text: t(component ? "ui.components.remove.again" : "ui.models.remove.again") }),
      ),
      el("details", { class: "muted" }, el("summary", { text: t("ui.models.remove.details") }), el("p", { text: t("ui.models.remove.details_body", { extra }) })),
      current ? el("label", { class: "check", for: "remove-current" }, current, el("span", { text: t("ui.models.remove.current", { count: impact.current }) })) : null,
      current ? help : null,
    ),
    action: { label: t("ui.models.remove.accept"), kind: "danger" },
    answer: () => agreeRemove({ current, help }),
    none: null,
  });
}

/**
 * Ask the server to remove an extra.
 * @param {Object} s - the state of the remover: `{extra, name, families, status, onRemoved, signal}`.
 * @param {boolean} consent - the person agreed.
 * @param {boolean} force - the current versions were accepted too.
 * @returns {Promise<Object>} the job, or the error that says what must be agreed first.
 */
function sendUninstall(s, consent, force) {
  return api("/api/ml/uninstall", { method: "POST", body: { extra: s.extra, consent, force }, quiet: true });
}

/**
 * Turn the Remove button off while its removal runs, and back on after.
 * @param {Object} s - the state of the remover (`button`, given by `bind` once the button exists).
 * @param {boolean} busy - whether the removal runs.
 */
function setBusy(s, busy) {
  if (s.button) {
    s.button.disabled = busy;
  }
}

/**
 * Keep the Remove button of a remover, so it is turned off while its removal runs.
 * @param {Object} s - the state of the remover.
 * @param {HTMLElement} button - the Remove button.
 */
function bindRemoveButton(s, button) {
  s.button = button;
}

/**
 * Follow the removal until it ends.
 * @param {Object} s - the state of the remover.
 * @param {string} id - the job id.
 */
async function followRemoval(s, id) {
  const { status } = s;
  status.textContent = t("ui.models.remove.running");
  setBusy(s, true);
  showCancel(s, id);
  const job = await pollJob(id, (update) => { status.textContent = update.state === "queued" ? t("ui.models.install.queued") : t("ui.models.remove.running"); }, s.signal).catch(() => null);
  showCancel(s, null);
  setBusy(s, false);
  if (job === null || s.signal.aborted) {
    return;
  }
  if (job.state === "done") {
    status.textContent = "";
    showToast(t("ui.models.remove.done", { name: s.name }), { kind: "success" });
    s.onRemoved();
    return;
  }
  status.textContent = job.state === "failed" ? codeText(job.error_code ?? "unknown", job.error_params ?? {}) : t("ui.models.remove.cancelled");
}

/**
 * Read what stops working (the answer without consent), ask, then queue the removal.
 * @param {Object} s - the state of the remover.
 */
async function removeExtra(s) {
  const { status } = s;
  status.textContent = "";
  const impact = await sendUninstall(s, false, false).then(() => null, (error) => error);
  if (impact?.code !== "uninstall_consent_required") {
    status.textContent = codeText(impact?.code ?? "unknown", impact?.params ?? {});
    return;
  }
  const answer = await askRemove(s, impact.params);
  if (!answer) {
    return;
  }
  try {
    const job = await sendUninstall(s, true, answer.force);
    await followRemoval(s, job.id);
  } catch (error) {
    status.textContent = codeText(error.code ?? "unknown", error.params ?? {});
  }
}

/**
 * Follow a removal of this extra that was already queued or running when the page opened.
 * @param {Object} s - the state of the remover.
 */
function resumeRemoval(s) {
  api(`/api/jobs?kind=${REMOVE_JOB}&${ACTIVE_QUERY}`, { quiet: true })
    .then((answer) => answer.jobs.find((job) => job.params.extra === s.extra))
    .then((job) => (job && !s.signal.aborted ? followRemoval(s, job.id) : undefined))
    .catch(() => undefined);
}

/**
 * Make the removal of an extra: read what stops working, ask, queue the job and follow it. The family menu and the
 * Settings list both use it, so the confirmation is the same.
 * @param {Object} options - how it works.
 * @param {string} options.extra - the extra to remove.
 * @param {string} options.name - what the person sees in the title and the toast.
 * @param {Array<Object>} options.families - the catalogue.
 * @param {HTMLElement} options.status - the line that tells how far the removal is.
 * @param {Function} options.onRemoved - called with no argument when the removal ended.
 * @param {AbortSignal} [options.signal] - stops following the job when the page is left.
 * @param {boolean} [options.component=false] - the removal starts from a component in Settings (its own wording, and
 *   it is installed again on the same page).
 * @returns {{remove: Function, resume: Function, cancel: HTMLElement, bind: Function}} `remove` asks and queues;
 *   `resume` follows a removal already running; `cancel` is the Cancel button shown while it runs; `bind` takes the
 *   Remove button, turned off while it runs.
 */
export function createRemover({ extra, name, families, status, onRemoved, signal = new AbortController().signal, component = false }) {
  const s = { extra, name, families, status, onRemoved, signal, component, button: null, jobId: null };
  s.cancel = cancelButton(s);
  return { remove: () => removeExtra(s), resume: () => resumeRemoval(s), cancel: s.cancel, bind: (button) => bindRemoveButton(s, button) };
}

/**
 * Make the Remove button of an installed family whose extra can be removed, with the line that follows the removal.
 * @param {Object} options - how it works.
 * @param {Object} options.family - a family of the catalogue with `can_remove`.
 * @param {Array<Object>} options.families - the catalogue.
 * @param {Function} options.onRemoved - called with no argument when the removal ended.
 * @param {AbortSignal} [options.signal] - stops following the job when the page is left.
 * @returns {HTMLElement} the button and its status line.
 */
export function createRemoveButton({ family, families, onRemoved, signal = new AbortController().signal }) {
  const status = el("span", { class: "install-status", role: "status" });
  const name = localized(family.name);
  const remover = createRemover({ extra: family.extra, name, families, status, onRemoved, signal });
  const label = t("ui.models.remove.named", { name });
  const button = el(
    "button",
    { type: "button", class: "btn btn-ghost btn-sm remove-extra", "aria-label": label, title: label, onclick: () => remover.remove() },
    icon("trash"),
    el("span", { text: t("ui.models.remove.button") }),
  );
  remover.bind(button);
  remover.resume();
  return el("span", { class: "remove-box" }, button, status, remover.cancel);
}
