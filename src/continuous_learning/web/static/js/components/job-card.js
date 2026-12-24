/**
 * The part of the cards of a job that every one shares: the running view (what is happening, the source, Cancel
 * with its consequence, a bar and the numbers) and the flow of drawing a state of the job. A card keeps the texts
 * of its job and the view of an ended one. The running view is built once per state and its numbers move in place,
 * so the focus stays on Cancel.
 * @module components/job-card
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { FINISHED_STATES } from "../shell/poll.js";

/**
 * The texts and the icon of a running job.
 * @typedef {Object} RunningView
 * @property {string} icon - the name of the icon.
 * @property {string} title - what is happening.
 * @property {string} source - where it goes or comes from.
 * @property {string} cancel - the label of Cancel.
 * @property {string} note - what Cancel does.
 * @property {string} progress - the key of the text of the numbers ("{done} of {total}").
 */

/**
 * Move the bar, the numbers and the title of a running job.
 * @param {Object} s - the state of the card.
 * @param {Object} job - the job.
 * @param {RunningView} view - the texts of the job.
 */
function showNumbers(s, job, view) {
  const { done = 0, total = 0 } = job.progress ?? {};
  if (total > 0) {
    s.liveBar.value = Math.round((done / total) * 100);
  } else {
    s.liveBar.removeAttribute("value");
  }
  s.liveLine.textContent = total > 0 ? t(view.progress, { done, total, count: total }) : "";
  s.liveTitle.textContent = view.title;
}

/**
 * Draw a running or waiting job.
 * @param {Object} s - the state of the card (`name`, `onCancel`).
 * @param {Object} job - the job.
 * @param {RunningView} view - the texts of the job.
 * @returns {HTMLElement[]} the content.
 */
function paintRunning(s, job, view) {
  const titleId = `${s.name}-card-title`;
  s.liveBar = el("progress", { class: "import-bar", max: "100", "aria-labelledby": titleId });
  s.liveLine = el("span", { class: "import-line" });
  s.liveTitle = el("h2", { class: "import-title", id: titleId });
  showNumbers(s, job, view);
  const cancel = el("button", { type: "button", class: "btn btn-secondary", disabled: job.cancel_requested === true, onclick: () => s.onCancel(job.id) }, icon("stop"), el("span", { text: view.cancel }));
  return [
    el("div", { class: "import-head" }, el("span", { class: "import-icon", "aria-hidden": "true" }, icon(view.icon)), el("div", { class: "import-text" }, s.liveTitle, el("p", { class: "muted import-source", text: view.source })), cancel),
    s.liveBar,
    el("div", { class: "import-numbers" }, s.liveLine),
    el("p", { class: "muted import-note", text: view.note }),
  ];
}

/**
 * Draw the card for the last job: nothing when there is none, the running view or the ended one.
 * @param {Object} s - the state of the card: `{name, job, element, signature, liveBar, liveLine, liveTitle, onCancel}`.
 * @param {Object} parts - what the card draws itself.
 * @param {Function} parts.tone - `tone(job)` gives "danger", "warn" or "ok" for an ended job.
 * @param {Function} parts.ended - `ended(s, job)` gives the content of an ended job.
 * @param {Function} parts.running - `running(job)` gives the `RunningView` of a job that has not ended.
 */
export function paintJob(s, { tone, ended, running }) {
  const { job, element } = s;
  element.hidden = job === null;
  if (job === null) {
    element.replaceChildren();
    return;
  }
  const over = FINISHED_STATES.includes(job.state);
  const shown = `${over}:${job.state}:${job.cancel_requested === true}:${job.id}`;
  if (!over && shown === s.signature && s.liveBar !== null) {  // only the numbers moved: keep Cancel (and its focus)
    showNumbers(s, job, running(job));
    return;
  }
  s.signature = shown;
  element.className = over ? `report report-compact report-${tone(job)} ${s.name}-card` : `import-card ${s.name}-card`;
  if (over) {
    s.liveBar = null;
    s.liveLine = null;
  }
  element.replaceChildren(...(over ? ended(s, job) : paintRunning(s, job, running(job))));
}
