/**
 * What every bar of suggestions shares, whatever the shape: the two ends of the slider ("Few and sure" and "Many and
 * risky") and the foot with the buttons of acceptance. The slider alone decides how many suggestions of the image are
 * shown: the level chips over the list pick the images, so the bar has no level toggles of its own. The button that
 * accepts the Likely suggestions in bulk names its reach: the job, the task or the project of the scope bar. Why no
 * suggestion can be Likely yet is one short line in the foot; the whole reason (and what the bar leaves unsaid) sits
 * behind a "?" beside it, so the bar keeps one row and the image keeps its height.
 * @module components/review/review-levels
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { createPopover } from "../popover.js";

/** The name of the button that accepts the Likely suggestions in bulk, by its reach. */
const BATCH_TEXTS = {
  job: "ui.likelybatch.button.job",
  task: "ui.likelybatch.button.task",
  project: "ui.likelybatch.button.project",
};

/**
 * Build the two ends of the slider into the state of the bar (`few` and `many`).
 * @param {Object} s - the state of the bar.
 */
export function buildEnds(s) {
  s.few = el("span", { class: "threshold-end" });
  s.many = el("span", { class: "threshold-end" });
}

/**
 * Write the words of the two ends of the slider.
 * @param {Object} s - the state of the bar (`few` and `many`).
 * @param {{few: string, many: string}} words - the text keys of the two ends.
 */
export function paintEnds(s, words) {
  s.few.textContent = t(words.few);
  s.many.textContent = t(words.many);
}

/**
 * Give the focus back to where it was before a question of the bar opened (Shift+A asks from the image).
 * @param {Object} s - the state of the bar (`askFrom`, the element that had the focus).
 */
export function returnFocus(s) {
  const from = s.askFrom;
  s.askFrom = null;
  if (from && from.isConnected && typeof from.focus === "function") {
    from.focus();
  }
}

/**
 * Name the button that accepts every Likely suggestion of the scope, with its reach.
 * @param {?{task: ?number, job: ?number}} scope - the task and job of the scope bar, or null for the whole project.
 * @returns {string} the text, e.g. "Accept all Likely (whole task)…".
 */
export function batchText(scope) {
  const reach = scope?.job != null ? "job" : scope?.task != null ? "task" : "project";
  return t(BATCH_TEXTS[reach]);
}

/**
 * Build the "?" of the bar into its state (`info`, `infoButton`, `infoPanel` and `reason`): a floating panel with the
 * whole reason no suggestion can be Likely yet, then the lines the bar adds.
 * @param {Object} s - the state of the bar.
 * @param {...HTMLElement} extra - the lines that follow the reason in the panel.
 */
export function buildInfo(s, ...extra) {
  s.reason = el("p", { class: "threshold-reason", hidden: true });
  s.infoButton = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm threshold-info-button", "aria-controls": "threshold-info" }, icon("help"));
  s.infoPanel = el("div", { class: "muted popover-panel threshold-info-panel", id: "threshold-info", hidden: true }, s.reason, ...extra);
  s.info = el("span", { class: "threshold-info" }, s.infoButton, s.infoPanel);
  createPopover({ wrapper: s.info, button: s.infoButton, panel: s.infoPanel });
}

/**
 * Write why no Likely suggestion can be accepted: a long reason (the version cannot call one Likely yet) leaves a short
 * line in the foot and goes whole into the panel of the "?".
 * @param {Object} s - the state of the bar (`why`, `reason` and `infoButton`).
 * @param {string} text - the reason, or "" when there is nothing to say.
 * @param {boolean} long - the text is the reason of the calibration, not a plain "none to accept".
 * @param {string} lead - the text key of the short line of a long reason.
 */
export function paintWhy(s, text, long, lead) {
  const reason = long && text !== "";
  s.why.textContent = reason ? t(lead) : text;
  s.why.hidden = text === "";
  s.why.classList.toggle("is-reason", reason);
  s.reason.textContent = reason ? text : "";
  s.reason.hidden = !reason;
  s.infoButton.setAttribute("aria-label", t("ui.review.threshold_info"));
  s.infoButton.title = s.infoButton.getAttribute("aria-label");
}
