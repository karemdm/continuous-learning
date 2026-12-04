/**
 * The install box of a family that is not installed (`needs_extra`): an "Install" button that asks for consent and
 * runs the installation as a job in the ML environment, with its progress; when the application cannot do it, the
 * exact command to run by hand. When the Python in use cannot receive packages and the application manages no ML
 * environment yet, the same consent also covers making that environment first (`ml_env_create`). When the job ends
 * the caller draws the page again, so the family can be chosen without restarting.
 * @module components/install-extra
 */

import { api, codeText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { localized } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";

export const INSTALL_JOB = "ml_install_extra";
export const CREATE_JOB = "ml_env_create";

/**
 * Tell whether the ML environment must be made before installing: the Python in use is the server's and cannot
 * receive packages (not a venv with pip).
 * @param {Object|null} envs - the answer of `GET /api/envs`, or null when it could not be read.
 * @returns {boolean} true when the application should make its own ML environment first.
 */
export function needsEnv(envs) {
  return Boolean(envs) && envs.ml.kind === "server" && !envs.ml.can_install;
}

/**
 * Ask whether the packages may be installed.
 * @param {Object} family - a family of the catalogue (`needs_extra`).
 * @param {boolean} [makeEnv=false] - the application makes its own ML environment first; the consent says so.
 * @returns {Promise<boolean>} true when the person agreed.
 */
export function askInstall(family, makeEnv = false) {
  return new Promise((resolve) => {
    let answered = false;
    openDialog({
      title: t("ui.models.install.title", { name: localized(family.name) }),
      body: el(
        "div",
        { class: "form" },
        el("p", { text: t("ui.models.install.body", { missing: family.missing.join(", "), extra: family.extra }) }),
        el(
          "ul",
          { class: "learn-consent-facts" },
          makeEnv ? el("li", { text: t("ui.models.install.env") }) : null,
          el("li", { text: t("ui.models.install.licence", { licence: family.licence?.code ?? "" }) }),
          el("li", { text: t("ui.models.install.job") }),
        ),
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
export function installProgress(job) {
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
 * @returns {HTMLElement} the box (a button, or the command when the application cannot install).
 */
export function createInstallBox({ family, onInstalled, signal = new AbortController().signal }) {
  const manual = () => el("span", { class: "install-manual" }, el("span", { class: "muted", text: t("ui.models.install.manual") }), el("code", { class: "install-command", text: family.install_command }));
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
