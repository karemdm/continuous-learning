/**
 * The painting of the box Label screen: buttons, strip counters, save state, zoom, queue position, Shapes tab and the scope selects. Each function reads the state of the screen and writes the DOM.
 * @module components/boxes/box-paint
 */

import { sectionHref } from "../../shell/current-project.js";
import { el } from "../../shell/dom.js";
import { formatNumber, formatZoom } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { paintIssuesFilter } from "../geometry-filter.js";
import { paintGeometry } from "../geometry-strip.js";
import { paintCheck } from "../label/label-check.js";
import { paintGoto } from "../label/label-goto.js";
import { saveErrorNodes } from "../label/label-save-error.js";
import { positionText, queueTitle } from "../label/label-queue.js";
import { canFinishJob, createScopeStrip, finishJob } from "../label/label-scope.js";
import { saved } from "./box-marks.js";
import { paintStrip } from "./box-strip.js";

/**
 * Go to another page of the app.
 * @param {string} href - the address (a hash).
 */
export function goTo(href) {
  window.location.hash = href;
}

/**
 * Write the texts of the buttons this screen adds or renames.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintButtons(s) {
  s.redo.querySelector("span").textContent = s.say("ui.boxes.redo");
  s.redo.title = s.say("ui.boxes.redo_hint");
  s.q("#label-clear span").textContent = s.say("ui.boxes.delete");
  s.q("#label-clear").title = s.say("ui.boxes.delete_hint");
  s.q("#label-clear").setAttribute("aria-label", s.say("ui.boxes.delete"));
  const fill = s.say("ui.boxes.fill", { value: formatNumber(s.fill) });  // the word says it is not the zoom
  s.fillButton.querySelector("span").textContent = fill;
  s.fillButton.querySelector(".label-fill-value").textContent = `${formatNumber(s.fill)}%`;  // the value alone, on a narrow bar
  s.fillButton.setAttribute("aria-label", fill);
  s.fillButton.title = s.say("ui.boxes.fill_hint");
  const state = currentState(s);
  const complete = Boolean(state?.complete);
  s.completeButton.disabled = state === null;
  const answering = s.q(".answer-buttons") !== null;  // Accept is the main action of the strip, so only one button is primary
  s.completeButton.classList.toggle("btn-primary", !complete && !answering);
  s.completeButton.classList.toggle("btn-secondary", complete || answering);
  // always the action: Mark complete while the image is in progress, Reopen once it is complete (the strip above the
  // image says the state), at every width
  s.completeButton.querySelector(".label-long").textContent = t(complete ? "ui.boxes.complete.reopen" : "ui.boxes.complete.mark");
  s.completeButton.querySelector(".label-short").textContent = t(complete ? "ui.boxes.complete.reopen" : "ui.boxes.complete.mark_short");
  s.completeButton.title = s.say(complete ? "ui.boxes.complete.hint_done" : "ui.boxes.complete.hint");
  s.threshold?.refresh();  // the line of an answered image tells whether it is complete
}

/**
 * Give the state of the image on screen (null before it is read).
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {Object|null} `{rev, boxes, complete, absent}`.
 */
export function currentState(s) {
  const image = s.queue.current();
  return image ? s.session.state(image.id) : null;
}

/**
 * Write the sentence of the help note and its button again (also when the language changes).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintHelp(s) {
  const note = s.q("#label-note");
  note.replaceChildren(el("span", { text: s.say("ui.boxes.help") }), el("button", { type: "button", class: "btn btn-secondary", text: t("ui.close"), onclick: () => note.toggleAttribute("hidden", true) }));
}

/**
 * Write the saving / saved / error state.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {"saving"|"saved"|"pending"|"error"} state - what the writes are doing (`pending`: a copy waits for Keep).
 * @param {Error} [error] - the error, for "error".
 */
export function paintSave(s, state, error) {
  const holder = s.q("#label-save");
  holder.dataset.state = state;
  s.q("#label-canvas").dataset.save = state === "error" ? "error" : "";  // the image is outlined while its write is not saved
  if (state === "error") {
    holder.hidden = false;  // a failed write shows even before an image is on screen
    s.retryLast = () => s.session.flush();
    holder.replaceChildren(...saveErrorNodes(error, () => s.retryLast?.()));
    s.draw?.save.replaceChildren(icon("warning"));  // Draw mode has room for the sign only; its top bar is not hidden from the live strip
    s.draw?.save.setAttribute("data-state", "error");
    return;
  }
  s.retryLast = null;
  if (state !== "saved") {
    holder.hidden = false;  // a write of this image: from now on it says how it went
  }
  holder.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, state === "saved" ? icon("check") : null), el("span", { text: t(`ui.label.save.${state}`) }));
  s.draw?.save.replaceChildren(...(state === "pending" ? [] : [state === "saved" ? icon("check") : el("span", { class: "draw-saving" })]));
  s.draw?.save.setAttribute("data-state", state);
}

/**
 * Show or hide "Next image ready" near the image counter (the encoding of the next image is cached).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} on - true when it is ready.
 */
export function paintNextReady(s, on) {
  const mark = s.q("#label-next-ready");
  mark.hidden = !on;
  mark.replaceChildren(...(on ? [el("span", { class: "label-next-mark", "aria-hidden": "true" }, icon("check")), el("span", { text: t("ui.sam.next_ready") })] : []));
}

/**
 * Write the heading of the list: its title, and the number of its images only when a level or a state narrows the
 * open tab (the tab has its own number).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintQueueCount(s) {
  const count = s.q("#label-queue-count");
  count.textContent = s.reviewFilter.openCount() === null ? t("ui.data.count", { count: s.queue.state().total }) : "";
  count.hidden = !count.textContent;
  s.q("#label-queue-title").textContent = t(queueTitle(s.filter));
}

/**
 * Show the queue count and enable the buttons that depend on the position.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintQueue(s) {
  paintCheck(s);
  paintIssuesFilter(s);
  const { total, loading } = s.queue.state();
  const index = s.queue.index();
  // while the list is being read it is not empty yet: "Loading…" instead of "No image in this list"
  s.q("#label-work").dataset.loading = String(s.firstLoad && index < 0);
  s.q("#label-position").textContent = index < 0 ? t(loading ? "ui.loading" : "ui.label.queue.empty") : positionText(s.filter, index, total);
  s.draw?.setPosition(s.q("#label-position").textContent);
  s.q("#label-prev").disabled = index <= 0;
  s.q("#label-next").disabled = index < 0 || index >= total - 1;
  paintGoto(s.q, index, total);
  paintQueueCount(s);
  s.reviewFilter.setOrderReady(s.queue.state().orderReady);
}

/**
 * Show the zoom, enable the zoom buttons and keep the lines of the boxes thin.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} zoom - 1 is "fit".
 */
export function paintZoom(s, zoom) {
  s.q("#label-zoom").textContent = formatZoom(zoom);
  s.q("#label-fit").disabled = zoom === 1;
  s.q("#label-zoom-out").disabled = zoom === 1;
  s.editor?.setZoom(zoom);
  s.review?.setZoom(zoom);
  s.errorLayer.setZoom(zoom);
}

/**
 * Draw the strip over the image (the selected box, or how many boxes there are) and the Info tab.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintCurrent(s) {
  paintStrip(s);
  paintGeometry(s);  // the outline follows the object while it is moved
  paintCheck(s);  // Confirm of "Check labels" waits while the image has no label
  paintButtons(s);  // Mark complete is the main action only while the strip offers no Accept
}

/**
 * Draw the Shapes tab from the boxes of the editor, and the classes marked not here in the Classes tab.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintShapes(s) {
  const state = currentState(s);
  s.shapes.update(s.editor.boxes(), s.selectedIds.length > 1 ? s.selectedIds : s.selectedId, state ? { complete: state.complete, absent: state.absent } : null, s.review.list(), s.review.selected()?.id ?? null);
  s.picker.setAbsent(state ? state.absent : [], [...new Set(s.editor.boxes().map((box) => box.class_id))]);  // the rows of the Classes tab
  s.tracks?.show(s.selectedIds.length > 1 ? null : s.editor.boxes().find((box) => box.id === s.selectedId) ?? null, s.editor.boxes());
  s.tabs.refresh();
  s.notes?.refresh();  // what a note is about, and the shape a new one would name
  paintButtons(s);
}

/**
 * Show how many suggested boxes of the image on screen the slider shows, and whether "Accept all" has any to take.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintThreshold(s) {
  if (s.shaped) {
    const own = s.review.model();  // the slider and the note follow the version of the suggestions on screen
    s.threshold.setScored(own === null ? s.scopeScored : s.review.scored());
    s.threshold.setSource(own !== null && s.loadedModel !== null && own !== s.loadedModel ? own : null);
    s.threshold.setScores(s.review.scores());
    if (s.threshold.value() !== s.appliedThreshold) {
      s.appliedThreshold = s.threshold.value();
      s.review.setThreshold(s.appliedThreshold);
    }
  }
  const tally = s.review.tally();
  const image = s.queue.current();
  if (tally.total > 0) {
    s.answeredFor = image?.id ?? null;
  } else if (image?.id !== s.answeredFor) {
    s.answeredFor = null;
  }
  s.threshold.reserve(s.answeredFor !== null);  // the bar keeps its place when the last suggestion is answered
  s.threshold.setTally({ ...tally, acceptable: s.review.acceptable() });
  // every suggested box of the image was answered: not an image whose suggestions are still loading
  if (image?.suggestion && tally.total === 0 && s.answeredFor === image.id) {
    s.queue.update(image.id, { suggestion: null });
  }
}

/**
 * Show the Task and Job selects in the header.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintScope(s) {
  const holder = s.q("#label-scope");
  holder.hidden = false;
  s.scopeBar.refresh();
  const strip = s.scope?.job != null && s.scopeInfo !== null ? createScopeStrip({ task: s.scopeInfo.task, job: s.scope.job, jobs: s.scopeInfo.jobs, state: s.scopeInfo.states[s.scope.job] ?? "new", canFinish: canFinishJob(s), onJob: (job) => goTo(sectionHref("label", s.scope.task, job)), onFinish: () => finishJob(s, paintScope) }) : null;
  holder.replaceChildren(s.scopeBar.element, ...(strip ? [strip] : []));
}

/**
 * Say something to a screen reader through the live strip.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} text - the sentence.
 */
export function announce(s, text) {
  s.q("#label-live").textContent = text;
}
