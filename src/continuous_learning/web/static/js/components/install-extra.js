/**
 * The install box of a family that is not installed (`needs_extra`): an "Install" button that asks for consent and
 * runs the installation as a job in the ML environment, with its progress; when the application cannot do it, the
 * exact command to run by hand. When the Python in use cannot receive packages and the application manages no ML
 * environment yet, the same consent also covers making that environment first (`ml_env_create`). When the job ends
 * the caller draws the page again, so the family can be chosen without restarting.
 *
 * An installed family whose extra the application installed has a "more" menu with Remove: the confirmation says
 * which families stop working and which versions of which projects use them (labels, versions and images are kept),
 * and asks for an extra check box when the current version of a type uses the extra.
 * @module components/install-extra
 */

import { api, codeText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { licenceName, localized } from "../shell/families.js";
import { formatList } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";
import { showToast } from "../shell/toast.js";
import { createMenu } from "./menu.js";

const INSTALL_JOB = "ml_install_extra";
const CREATE_JOB = "ml_env_create";
const REMOVE_JOB = "ml_uninstall_extra";

/**
 * Tell whether the ML environment must be made before installing: the Python in use is the server's and cannot
 * receive packages (not a venv with pip).
 * @param {Object|null} envs - the answer of `GET /api/envs`, or null when it could not be read.
 * @returns {boolean} true when the application should make its own ML environment first.
 */
function needsEnv(envs) {
  return Boolean(envs) && envs.ml.kind === "server" && !envs.ml.can_install;
}

/**
 * Ask whether the additional components may be installed (the package names stay in the details).
 * @param {Object} family - a family of the catalogue (`needs_extra`).
 * @param {boolean} [makeEnv=false] - the application makes its own ML environment first; the consent says so.
 * @returns {Promise<boolean>} true when the person agreed.
 */
function askInstall(family, makeEnv = false) {
  return new Promise((resolve) => {
    let answered = false;
    openDialog({
      title: t("ui.models.install.title", { name: localized(family.name) }),
      body: el(
        "div",
        { class: "form" },
        el("p", { text: t("ui.models.install.body") }),
        el(
          "ul",
          { class: "learn-consent-facts" },
          makeEnv ? el("li", { text: t("ui.models.install.env") }) : null,
          el("li", { text: t("ui.models.install.licence", { licence: licenceName(family.licence?.code) }) }),
          el("li", { text: t("ui.models.install.job") }),
        ),
        el("details", { class: "muted" }, el("summary", { text: t("ui.models.install.details") }), el("p", { text: t("ui.models.install.details_body", { missing: formatList(family.missing), extra: family.extra }) })),
      ),
      actions: [{ label: t("ui.models.install.accept"), kind: "primary", onClick: () => { answered = true; resolve(true); } }],
      onClose: () => {
        if (!answered) {
          resolve(false);
        }
      },
    });
  });
}

/**
 * Say how far an installation job is.
 * @param {Object} job - the job as the API gives it.
 * @returns {string} "Waiting for the other jobs..." while queued, else "Installing..." with the percent when known.
 */
function installProgress(job) {
  if (job.state === "queued") {
    return t("ui.models.install.queued");
  }
  if (job.kind === CREATE_JOB) {
    return t("ui.models.install.preparing");
  }
  const { done = 0, total = 0 } = job.progress ?? {};
  return total > 0 ? t("ui.models.install.running_percent", { percent: Math.round((100 * done) / total) }) : t("ui.models.install.running");
}

/**
 * Make the install box of a family.
 * @param {Object} options - how it works.
 * @param {Object} options.family - a family of the catalogue with `status` `needs_extra`.
 * @param {Function} options.onInstalled - called with no argument when the installation ended and the family is ready.
 * @param {AbortSignal} [options.signal] - stops following the job when the page is left.
 * @returns {HTMLElement} the box (a button, or a note pointing to the install guide when the application cannot install).
 */
export function createInstallBox({ family, onInstalled, signal = new AbortController().signal }) {
  const manual = () => el("span", { class: "install-manual muted", text: t("ui.models.install.manual") });
  const status = el("span", { class: "install-status", role: "status" });
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.install.button") });
  const box = el("span", { class: "install-box" }, family.can_install ? button : manual(), status);

  /**
   * Follow a job until it ends, then draw the page again or say why it failed.
   * @param {string} id - the job id.
   * @param {Function} [then] - called instead of the end of the installation when the job is done (after making the environment).
   */
  async function follow(id, then = null) {
    button.disabled = true;
    const job = await pollJob(id, (update) => { status.textContent = installProgress(update); }, signal).catch(() => null);
    if (job === null || signal.aborted) {
      return;
    }
    if (job.state === "done" && then) {
      await then();
      return;
    }
    if (job.state === "done") {
      status.textContent = t("ui.models.install.done");
      onInstalled();
      return;
    }
    button.disabled = false;
    status.textContent = job.state === "failed" ? codeText(job.error_code ?? "unknown", job.error_params ?? {}) : t("ui.models.install.cancelled");
  }

  /**
   * Say why a request was refused; show the command when the application cannot install.
   * @param {Object} error - the error of the request.
   */
  function refused(error) {
    button.disabled = false;
    status.textContent = codeText(error.code ?? "unknown", error.params ?? {});
    if (["extra_install_unavailable", "ml_env_external"].includes(error.code)) {
      box.replaceChildren(manual(), status);
    }
  }

  /** Queue the installation of the extra and follow it. */
  async function install() {
    try {
      const job = await api("/api/ml/install", { method: "POST", body: { family: family.id, consent: true }, quiet: true });
      await follow(job.id);
    } catch (error) {
      refused(error);
    }
  }

  button.addEventListener("click", async () => {
    const envs = await api("/api/envs", { quiet: true }).catch(() => null);
    const makeEnv = needsEnv(envs);
    if (!(await askInstall(family, makeEnv))) {
      return;
    }
    button.disabled = true;
    if (!makeEnv) {
      await install();
      return;
    }
    try {
      const job = await api("/api/envs/ml/create", { method: "POST", body: { consent: true }, quiet: true });
      await follow(job.id, install);
    } catch (error) {
      refused(error);
    }
  });
  if (family.can_install) {
    api("/api/jobs", { quiet: true })
      .then((answer) => answer.jobs.find((job) => job.kind === INSTALL_JOB && job.params.extra === family.extra && ["queued", "running"].includes(job.state)))
      .then((job) => (job && !signal.aborted ? follow(job.id) : undefined))
      .catch(() => undefined);
  }
  return box;
}

/**
 * Ask whether an extra may be removed, saying what stops working and what is kept.
 * @param {string} name - what the person sees (a family, or the name of the component).
 * @param {string} extra - the extra (shown in the details only).
 * @param {Array<Object>} families - the catalogue (the families that share the extra are named).
 * @param {{versions: number, current: number, projects: Array<string>}} impact - the versions that use the extra.
 * @returns {Promise<{force: boolean}|null>} the answer (`force` when the current versions were accepted too), or null.
 */
function askRemove(name, extra, families, impact) {
  return new Promise((resolve) => {
    let answered = false;
    const users = families.filter((item) => item.extra === extra).map((item) => localized(item.name));
    const current = impact.current > 0 ? el("input", { type: "checkbox", id: "remove-current", "aria-describedby": "remove-current-help" }) : null;
    const help = el("p", { class: "muted", id: "remove-current-help", role: "status" });
    openDialog({
      title: t("ui.models.remove.title", { name }),
      body: el(
        "div",
        { class: "form" },
        el("p", { text: t("ui.models.remove.body") }),
        el(
          "ul",
          { class: "learn-consent-facts" },
          el("li", { text: t("ui.models.remove.families", { names: formatList(users) }) }),
          impact.versions > 0 ? el("li", { text: t("ui.models.remove.versions", { count: impact.versions, projects: formatList(impact.projects) }) }) : null,
          el("li", { text: t("ui.models.remove.kept") }),
          el("li", { text: t("ui.models.remove.again") }),
        ),
        el("details", { class: "muted" }, el("summary", { text: t("ui.models.remove.details") }), el("p", { text: t("ui.models.remove.details_body", { extra }) })),
        current ? el("label", { class: "check", for: "remove-current" }, current, el("span", { text: t("ui.models.remove.current", { count: impact.current }) })) : null,
        current ? help : null,
      ),
      actions: [{
        label: t("ui.models.remove.accept"),
        kind: "danger",
        onClick: () => {
          if (current && !current.checked) {
            help.textContent = t("ui.models.remove.current_needed");
            current.focus();
            return false;
          }
          answered = true;
          resolve({ force: current !== null });
          return true;
        },
      }],
      onClose: () => {
        if (!answered) {
          resolve(null);
        }
      },
    });
  });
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
 * @returns {{remove: Function, resume: Function}} `remove` asks and queues; `resume` follows a removal already running.
 */
export function createRemover({ extra, name, families, status, onRemoved, signal = new AbortController().signal }) {
  const send = (consent, force) => api("/api/ml/uninstall", { method: "POST", body: { extra, consent, force }, quiet: true });

  /**
   * Follow the removal until it ends.
   * @param {string} id - the job id.
   */
  async function follow(id) {
    status.textContent = t("ui.models.remove.running");
    const job = await pollJob(id, (update) => { status.textContent = update.state === "queued" ? t("ui.models.install.queued") : t("ui.models.remove.running"); }, signal).catch(() => null);
    if (job === null || signal.aborted) {
      return;
    }
    if (job.state === "done") {
      status.textContent = "";
      showToast(t("ui.models.remove.done", { name }), { kind: "success" });
      onRemoved();
      return;
    }
    status.textContent = job.state === "failed" ? codeText(job.error_code ?? "unknown", job.error_params ?? {}) : t("ui.models.remove.cancelled");
  }

  /** Read what stops working (the answer without consent), ask, then queue the removal. */
  async function remove() {
    status.textContent = "";
    const impact = await send(false, false).then(() => null, (error) => error);
    if (impact?.code !== "uninstall_consent_required") {
      status.textContent = codeText(impact?.code ?? "unknown", impact?.params ?? {});
      return;
    }
    const answer = await askRemove(name, extra, families, impact.params);
    if (!answer) {
      return;
    }
    try {
      const job = await send(true, answer.force);
      await follow(job.id);
    } catch (error) {
      status.textContent = codeText(error.code ?? "unknown", error.params ?? {});
    }
  }

  /** Follow a removal of this extra that was already queued or running when the page opened. */
  function resume() {
    api("/api/jobs", { quiet: true })
      .then((answer) => answer.jobs.find((job) => job.kind === REMOVE_JOB && job.params.extra === extra && ["queued", "running"].includes(job.state)))
      .then((job) => (job && !signal.aborted ? follow(job.id) : undefined))
      .catch(() => undefined);
  }
  return { remove, resume };
}

/**
 * Make the "more" menu of an installed family whose extra can be removed, with the line that follows the removal.
 * @param {Object} options - how it works.
 * @param {Object} options.family - a family of the catalogue with `can_remove`.
 * @param {Array<Object>} options.families - the catalogue.
 * @param {Function} options.onRemoved - called with no argument when the removal ended.
 * @param {AbortSignal} [options.signal] - stops following the job when the page is left.
 * @returns {HTMLElement} the menu and its status line.
 */
export function createRemoveMenu({ family, families, onRemoved, signal = new AbortController().signal }) {
  const status = el("span", { class: "install-status", role: "status" });
  const name = localized(family.name);
  const remover = createRemover({ extra: family.extra, name, families, status, onRemoved, signal });
  const menu = createMenu({ label: t("ui.models.remove.menu", { name }), items: [{ label: t("ui.models.remove.button"), icon: "trash", danger: true, onSelect: remover.remove }] });
  remover.resume();
  return el("span", { class: "remove-box" }, menu, status);
}
