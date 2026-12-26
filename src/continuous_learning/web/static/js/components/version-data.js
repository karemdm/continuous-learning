/**
 * "Export the data of this version" (Models > Versions): the images a version learned from go to `train` and the
 * images it was measured on to `test`, from the ids the version kept, with the labels they have now and the same
 * format and manifest as a training set of Data > Export. The export runs in the queue; a message says where the
 * files went when it is done, also after a reload of the page.
 * @module components/version-data
 */

import { codeText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { FINISHED_STATES, pollJob, reportOnce } from "../shell/poll.js";
import { showToast } from "../shell/toast.js";
import { showPathToast } from "./path-line.js";
import { createFolderField, createFormatChoice, formatBody, rememberFormat, sendToFolder } from "./training-set-form.js";

/**
 * Say what a finished export wrote.
 * @param {number} number - the version.
 * @param {Object} ended - the finished job.
 * @returns {string} the sentence: the folder and the images of train and test.
 */
export function versionDataText(number, ended) {
  const counts = ended.result?.counts ?? {};
  const folder = ended.result?.folder ?? ended.params?.folder ?? "";
  return t("ui.versiondata.done", { model: number, folder, train: counts.train ?? 0, test: counts.test ?? 0 });
}

/**
 * Follow the export and tell how it ended.
 * @param {Object} ctx - what the page knows (`signal`).
 * @param {Object} job - the queued job.
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when it ended or the page was left.
 */
async function report(ctx, job, number) {
  showToast(t("ui.versiondata.working", { model: number }), { kind: "info" });
  const ended = await pollJob(job.id, () => undefined, ctx.signal);
  if (ended === null) {
    return;
  }
  if (ended.state === "done" && ended.result?.cancelled !== true) {
    showPathToast(versionDataText(number, ended), ended.result?.folder ?? ended.params?.folder ?? "");
  } else if (ended.state === "failed") {
    showToast(codeText(ended.error_code ?? "unknown", ended.error_params ?? {}), { kind: "error" });
  } else {
    showToast(t("ui.models.export.cancelled"), { kind: "info" });
  }
}

/**
 * Tell how the export ends, once for each job.
 * @param {Object} ctx - what the page knows (`signal`).
 * @param {Object} job - the queued job.
 * @param {number} number - the version.
 * @returns {Promise<void>} resolves when it ended, the page was left or another report already follows the job.
 */
function follow(ctx, job, number) {
  return reportOnce(job.id, () => report(ctx, job, number));
}

/**
 * After a reload, follow again the exports of the data of a version of the type still in the queue, so the message
 * that tells where the files went still comes.
 * @param {Object} ctx - what the page knows (`project`, `signal`).
 * @param {Object[]} jobs - the jobs of the project, as `GET /api/jobs` gives them.
 */
export function resumeVersionData(ctx, jobs) {
  for (const job of jobs) {
    const mine = job.kind === "export_dataset" && Number.isInteger(job.params?.version) && job.params?.type === ctx.project.type;
    if (mine && !FINISHED_STATES.includes(job.state)) {
      follow(ctx, job, job.params.version);
    }
  }
}

/**
 * Queue the export; the dialog closes once it is queued.
 * @param {Object} ctx - what the page knows (`project`, `base`, `signal`).
 * @param {number} number - the version.
 * @param {Object} format - the format choice (`chosen`).
 * @param {Object} folder - the folder field.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open.
 */
async function startVersionData(ctx, number, format, folder) {
  const job = await sendToFolder(folder, `${ctx.base}/models/${number}/export-data`, formatBody(ctx.project.type, format.chosen));
  if (job === null) {
    return false;
  }
  rememberFormat(format.chosen);
  window.setTimeout(() => follow(ctx, job, number), 0);
  return undefined;
}

/**
 * Open the dialog that exports the data of a version.
 * @param {Object} ctx - what the page knows (`project`, `base`, `signal`).
 * @param {number} number - the version.
 */
export function openVersionData(ctx, number) {
  const format = createFormatChoice(ctx.project.type, ctx.project.multi_label === true);
  const folder = createFolderField("version-data-folder", ctx.project.id);
  const facts = el("ul", { class: "learn-consent-facts" }, el("li", { text: t("ui.versiondata.train") }), el("li", { text: t("ui.versiondata.test") }), el("li", { text: t("ui.versiondata.labels", { model: number }) }));
  const body = el("div", { class: "form" }, el("p", { text: t("ui.versiondata.intro", { model: number }) }), facts, format.element, folder.element, folder.general);
  const start = () => startVersionData(ctx, number, format, folder);
  openDialog({ title: t("ui.versiondata.title", { model: number }), body, initialFocus: "#version-data-folder", actions: [{ label: t("ui.export.start"), kind: "primary", onClick: start }] });
}
