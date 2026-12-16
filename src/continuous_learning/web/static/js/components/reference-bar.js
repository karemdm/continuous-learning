/**
 * The line of the Data page about reference labels: how many images are kept to measure (hidden while the
 * person labels), how many left the evaluation because the person labelled them, how well the person's labels
 * agree with the dataset's, and the "Show reference labels" switch.
 *
 * The "Keep some to measure" button is how a person who labels by hand gets images to measure: it is shown
 * whenever the project has labelled images, also when no reference exists yet.
 *
 * The switch is off by default: a reference label is the answer of the dataset, and seeing it while labelling
 * would bias the person. The Label screen has no such switch and never asks the server for the answers. The
 * line is hidden while the project has neither reference labels nor labelled images. It is one line: the sentence ends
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
import { typePath } from "../shell/types.js";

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
 * Create the line.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type.
 * @param {boolean} options.show - whether the reference labels are shown on the thumbnails now.
 * @param {Function} options.onToggle - called with the new value when the person flips the switch.
 * @param {Function} options.onReserve - called when the person asks to keep some labelled images to measure.
 * @param {Function} [options.onCount] - called with the images kept to measure each time the counts are read.
 * @returns {Object} the line: `element`, `reload()` (read the counts again), `setActive(on)` (the "Kept to measure"
 *   chip is on: the sentence about them shows) and `refresh()` (texts again).
 */
export function createReferenceBar({ projectId, type, show, onToggle, onReserve, onCount = null }) {
  let data = null;
  let active = false;
  let labeled = 0;
  const note = el("p", { class: "reference-note", role: "status" });
  const check = el("input", { type: "checkbox", id: "show-reference" });
  check.checked = show;
  check.addEventListener("change", () => onToggle(check.checked));
  const label = el("span");
  const reserve = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "reserve-open" });
  reserve.addEventListener("click", onReserve);
  const toggle = el("label", { class: "check reference-toggle", for: "show-reference" }, check, label);
  const closedKey = `reference_none_closed_${projectId}_${type}`;
  let closed = readSetting(closedKey, "") === "1";
  const close = el("button", { type: "button", class: "btn btn-ghost btn-icon btn-sm reference-close" }, icon("close"));
  close.addEventListener("click", () => {
    closed = true;
    writeSetting(closedKey, "1");
    paint();
  });
  const element = el("div", { class: "reference-bar", hidden: true }, note, reserve, toggle, close);

  /**
   * Draw the sentence and the switch.
   */
  function paint() {
    const none = data !== null && data.total + data.seen === 0;
    element.hidden = data === null || data.total + data.seen + labeled === 0 || (none && closed);
    if (data === null) {
      return;
    }
    close.hidden = !none;  // only the notice that nothing is kept to measure can be closed
    close.setAttribute("aria-label", t("ui.close"));
    close.title = t("ui.close");
    label.textContent = t("ui.reference.show");
    reserve.textContent = t("ui.reference.reserve.button");
    reserve.hidden = labeled === 0;
    toggle.hidden = data.total + data.seen === 0;
    const quiet = data.total + data.seen > 0 && !active;  // the long sentence about them is the answer to the chip
    note.hidden = quiet && reserve.hidden;
    if (data.total + data.seen === 0) {
      note.textContent = t("ui.reference.none");
      note.title = note.textContent;
      return;
    }
    if (quiet) {  // a short sentence, so "Keep some to measure..." never stands alone
      note.textContent = t("ui.reference.kept_short", { count: data.total, images: formatNumber(data.total) });
      note.removeAttribute("title");
      return;
    }
    const parts = [t("ui.reference.total", { count: data.total, images: formatNumber(data.total) })];
    if (data.seen > 0) {
      parts.push(t("ui.reference.seen", { count: data.seen, images: formatNumber(data.seen) }));
    }
    parts.push(agreementText(data));
    note.textContent = parts.filter(Boolean).join(" ");
    note.title = note.textContent;  // the strip is clamped on a phone; the whole sentence stays reachable
  }

  /**
   * Read the counts of the references from the server.
   * @returns {Promise<void>} resolves when the line is drawn.
   */
  async function reload() {
    try {
      const summary = await api(`${typePath(projectId, type)}/labels/summary`, { quiet: true });
      data = summary.reference;
      labeled = summary.labeled;
    } catch (error) {
      data = null;  // no line rather than a wrong one
    }
    onCount?.(data === null ? null : data.total);
    paint();
  }

  return {
    element,
    reload,
    /**
     * Say whether the "Kept to measure" chip is on.
     * @param {boolean} on - true while the list shows the images kept to measure.
     */
    setActive(on) {
      active = on;
      paint();
    },
    refresh: paint,
  };
}
