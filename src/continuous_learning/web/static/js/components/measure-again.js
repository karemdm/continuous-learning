/**
 * "Measure again" of a version of boxes, polygons or masks: a job that predicts again on the reference images the version has now.
 * While it runs the card shows the job (Cancel); when it ends the caller reads the card again. Nothing is promoted and
 * no threshold changes: only the numbers of the measure are made again.
 * @module components/measure-again
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";

/**
 * Draw the job card: the words, and Cancel while it runs.
 * @param {string} text - what the card says.
 * @param {Array<HTMLElement|null>} actions - the buttons.
 * @returns {HTMLElement} the card (a polite status).
 */
function drawCard(text, actions) {
  return el("div", { class: "notice notice-info", role: "status" }, el("p", { text }), ...actions.filter(Boolean));
}

/**
 * Ask the server to cancel the job of a measure; the card shows that it is being cancelled.
 * @param {{job: ?{id: string}, cancel: HTMLElement}} run - the job (once started) and its Cancel button.
 * @returns {Promise<void>} resolves when the request ended.
 */
async function cancelMeasure(run) {
  run.cancel.disabled = true;
  run.cancel.textContent = t("ui.evaluate.box.measure_cancelling");
  try {
    await api(`/api/jobs/${run.job.id}/cancel`, { method: "POST", quiet: true });
  } catch (cause) {
    /* the job may have ended in the meantime: the poll shows how */
  }
}

/**
 * Start the measure of a version again and follow it until it ends.
 * @param {{base: string, number: number, host: HTMLElement, signal: AbortSignal}} options - the type path, the
 *   version, where the card is drawn and the signal that stops the following.
 * @returns {Promise<boolean>} true when the measure was made (the caller reads the card again); false when it was
 *   cancelled, failed (the card says why and offers Try again) or the page was left.
 */
export async function measureAgain({ base, number, host, signal }) {
  const run = { job: null, cancel: null };
  run.cancel = el("button", {
    type: "button",
    class: "btn btn-secondary btn-sm",
    text: t("ui.evaluate.box.measure_cancel"),
    onclick: () => cancelMeasure(run),
  });
  host.replaceChildren(drawCard(t("ui.evaluate.box.measuring"), [run.cancel]));
  try {
    run.job = await api(`${base}/models/${number}/measure`, { method: "POST", body: {}, quiet: true });
    const ended = await pollJob(run.job.id, () => undefined, signal);
    if (ended === null) {
      return false;
    }
    if (ended.state === "done" && ended.result?.cancelled !== true) {
      host.replaceChildren();
      return true;
    }
    const retry = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.retry"), onclick: () => measureAgain({ base, number, host, signal }) });
    host.replaceChildren(drawCard(ended.state === "failed" ? t("ui.evaluate.box.measure_failed") : t("ui.evaluate.box.measure_cancelled"), [retry]));
  } catch (error) {
    const retry = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.retry"), onclick: () => measureAgain({ base, number, host, signal }) });
    host.replaceChildren(drawCard(errorText(error), [retry]));
  }
  return false;
}
