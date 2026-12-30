/**
 * The line of the Data page about reference labels: how many images are kept to measure (hidden while the
 * person labels), how many left the evaluation because the person labelled them, how well the person's labels
 * agree with the dataset's, and the "Reveal the reference answers" switch.
 *
 * The "Keep some to measure" button is how a person who labels by hand gets images to measure: it is shown
 * whenever the project has labelled images, also when no reference exists yet.
 *
 * The switch is off by default: a reference label is the answer of the dataset, and seeing it while labelling
 * would bias the person. The Label screen has no such switch and never asks the server for the answers. The
 * line is hidden while the project has neither reference labels nor labelled images, and under "To review", whose
 * toggle "Include images kept to measure" already counts them. It is one line: the sentence ends
 * in an ellipsis (whole in its tooltip), and "No image is kept to measure" can be closed (remembered per project and
 * type in the browser) until some images are kept to measure.
 * @module components/reference-bar
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { ANOMALY, typePath } from "../shell/types.js";

/**
 * Write the sentence about the labels of the person that were compared with the reference.
 * @param {{paired: number, agree: number}} data - the counts of the summary.
 * @returns {string} for example "Your labels agree with the dataset on 83% of 12 images", or "" when none were compared.
 */
function agreementText(data) {
  if (data.paired === 0) {
    return "";
  }
  return t("ui.reference.agreement", { count: data.paired, percent: Math.round((100 * data.agree) / data.paired), images: formatNumber(data.paired) });
}

/**
 * Draw the sentence and the switch.
 * @param {Object} state - the line: its elements (`element`, `note`, `label`, `reserve`, `toggle`, `close`) and what it
 *   shows (`data`, `labeled`, `active`, `closed`).
 */
function paintBar(state) {
  const none = state.data !== null && state.data.total + state.data.seen === 0;
  // under "To review" the toggle "Include images kept to measure (n)" already says it: the line steps aside
  state.element.hidden = state.reviewing || state.data === null || state.data.total + state.data.seen + state.labeled === 0 || (none && state.closed);
  if (state.data === null) {
    return;
  }
  state.close.hidden = !none;  // only the notice that nothing is kept to measure can be closed
  state.close.setAttribute("aria-label", t("ui.close"));
  state.close.title = t("ui.close");
  state.label.textContent = t("ui.reference.show");
  state.reserve.textContent = t("ui.reference.reserve.button");
  state.reserve.hidden = state.labeled === 0;
  state.toggle.hidden = state.data.total + state.data.seen === 0;
  const quiet = state.data.total + state.data.seen > 0 && !state.active;  // the long sentence about them is the answer to the chip
  state.note.hidden = quiet && state.reserve.hidden;
  if (state.data.total + state.data.seen === 0) {
    // an anomaly model is measured on defect images too: keeping only Normal ones would not measure it
    state.note.textContent = t(state.type === ANOMALY ? "ui.reference.none_anomaly" : "ui.reference.none");
    state.note.title = state.note.textContent;
    return;
  }
  if (quiet) {  // a short sentence, so "Keep some to measure..." never stands alone
    state.note.textContent = t("ui.reference.kept_short", { count: state.data.total, images: formatNumber(state.data.total) });
    state.note.removeAttribute("title");
    return;
  }
  const parts = [t("ui.reference.total", { count: state.data.total, images: formatNumber(state.data.total) })];
  if (state.data.seen > 0) {
    parts.push(t("ui.reference.seen", { count: state.data.seen, images: formatNumber(state.data.seen) }));
  }
  parts.push(agreementText(state.data));
  state.note.textContent = parts.filter(Boolean).join(" ");
  state.note.title = state.note.textContent;  // the strip is clamped on a phone; the whole sentence stays reachable
}

/**
 * Read the counts of the references from the server.
 * @param {Object} state - the line (see `paintBar`), with `projectId`, `type` and `onCount` too.
 * @returns {Promise<void>} resolves when the line is drawn.
 */
async function reloadBar(state) {
  try {
    const summary = await api(`${typePath(state.projectId, state.type)}/labels/summary`, { quiet: true });
    state.data = summary.reference;
    state.labeled = summary.labeled;
  } catch (error) {
    state.data = null;  // no line rather than a wrong one
  }
  state.onCount?.(state.data === null ? null : state.data.total);
  paintBar(state);
}

/**
 * Close the notice that nothing is kept to measure, and remember it.
 * @param {Object} state - the line (see `paintBar`), with `closedKey` too.
 */
function closeNotice(state) {
  state.closed = true;
  writeSetting(state.closedKey, "1");
  paintBar(state);
}

/**
 * Create the line.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @param {boolean} options.show - whether the reference labels are shown on the thumbnails now.
 * @param {Function} options.onToggle - called with the new value when the person flips the switch.
 * @param {Function} options.onReserve - called when the person asks to keep some labelled images to measure.
 * @param {Function} [options.onCount] - called with the images kept to measure each time the counts are read.
 * @returns {Object} the line: `element`, `reload()` (read the counts again), `setActive(on)` (the "Kept to measure"
 *   chip is on: the sentence about them shows), `setReviewing(on)` (the suggestions to review are listed: the line
 *   is hidden) and `refresh()` (texts again).
 */
export function createReferenceBar({ projectId, type, show, onToggle, onReserve, onCount = null }) {
  const note = el("p", { class: "reference-note", role: "status" });
  const check = el("input", { type: "checkbox", id: "show-reference" });
  check.checked = show;
  check.addEventListener("change", () => onToggle(check.checked));
  const label = el("span");
  const reserve = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "reserve-open" });
  reserve.addEventListener("click", onReserve);
  const toggle = el("label", { class: "check reference-toggle", for: "show-reference" }, check, label);
  const closedKey = `reference_none_closed_${projectId}_${type}`;
  const close = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm reference-close" }, icon("close"));
  const element = el("div", { class: "reference-bar", hidden: true }, note, reserve, toggle, close);
  const state = {
    projectId, type, onCount, closedKey, element, note, label, reserve, toggle, close,
    data: null, active: false, reviewing: false, labeled: 0, closed: readSetting(closedKey, "") === "1",
  };
  close.addEventListener("click", () => closeNotice(state));

  return {
    element,
    reload: () => reloadBar(state),
    /**
     * Say whether the "Kept to measure" chip is on.
     * @param {boolean} on - true while the list shows the images kept to measure.
     */
    setActive(on) {
      state.active = on;
      paintBar(state);
    },
    /**
     * Say whether the list shows the suggestions to review, whose own toggle counts the images kept to measure.
     * @param {boolean} on - true while "To review" is open: the line is hidden.
     */
    setReviewing(on) {
      state.reviewing = on;
      paintBar(state);
    },
    refresh: () => paintBar(state),
  };
}
