/**
 * The options of Evaluate for a type of boxes, polygons and masks, kept per project and type: "Leave out difficult
 * objects" (off by default). When it is on, a reference box or polygon flagged Difficult is not counted as a miss when
 * a version does not find it, and a box or mask a version draws on it is not counted as wrong (the usual VOC rule). The choice is saved at
 * once; the measure of a version follows it the next time the version is measured, and the comparison and the groups
 * follow it when they are asked.
 * @module components/evaluate-options
 */

import { api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Read the options of a type.
 * @param {string} base - the address of the type in the API.
 * @returns {Promise<boolean>} whether difficult objects are left out.
 */
export async function readLeaveOut(base) {
  const answer = await api(`${base}/evaluate-options`, { quiet: true });
  return answer.leave_out_difficult === true;
}

/**
 * Save the choice the check box shows; when it fails the box goes back and the line says why.
 * @param {string} base - the address of the type in the API.
 * @param {HTMLInputElement} input - the check box.
 * @param {HTMLElement} status - the line for an error.
 * @param {Function} onChange - called with the new choice after it was saved.
 * @returns {Promise<void>} when the choice was saved or refused.
 */
async function saveChoice(base, input, status, onChange) {
  const wanted = input.checked;
  input.disabled = true;
  status.hidden = true;
  try {
    const saved = await api(`${base}/evaluate-options`, { method: "PUT", body: { leave_out_difficult: wanted }, quiet: true });
    input.checked = saved.leave_out_difficult === true;
    onChange(input.checked);
  } catch (error) {
    input.checked = !wanted;
    status.textContent = errorText(error);
    status.hidden = false;
  } finally {
    input.disabled = false;
  }
}

/**
 * Create the option: a check box with its help line.
 * @param {string} base - the address of the type in the API.
 * @param {boolean} leaveOut - the saved choice.
 * @param {Function} onChange - called with the new choice after it was saved.
 * @param {boolean} shapes - true for polygons and masks (the help line speaks of objects), false for boxes.
 * @returns {{element: HTMLElement}} the block to place in the page.
 */
export function createEvaluateOptions(base, leaveOut, onChange, shapes = false) {
  const status = el("p", { class: "notice-inline", role: "status", hidden: true });
  const input = el("input", { type: "checkbox", id: "evaluate-leave-out", "aria-describedby": "evaluate-leave-out-help", checked: leaveOut });
  input.addEventListener("change", () => saveChoice(base, input, status, onChange));
  const element = el("div", { class: "evaluate-options" }, el("label", { class: "check", for: "evaluate-leave-out" }, input, el("span", { text: t("ui.evaluate.options.leave_out") })), el("p", { class: "muted", id: "evaluate-leave-out-help", text: t(shapes ? "ui.evaluate.options.leave_out_help_shapes" : "ui.evaluate.options.leave_out_help") }), status);
  return { element };
}
