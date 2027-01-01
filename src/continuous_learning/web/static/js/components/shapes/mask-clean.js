/**
 * The dialog of Clean up: a size in pixels of the image, and the count of the holes and specks under it that the
 * selected masks (or every mask of the image) would lose, shown before the person applies it. Applying is one undo
 * step of the editor (`mask-actions.js`).
 * @module components/shapes/mask-clean
 */

import { Debounce } from "../../shell/debounce.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { applyClean, cleanPlan, cleanTargets } from "./mask-actions.js";
import { say } from "./polygon-query.js";

const SIZE_KEY = "clean_size";
/** The size Clean up starts from, in pixels of the image. */
export const CLEAN_DEFAULT = 50;
const CLEAN_MAX = 100000;
const RECOUNT_MS = 150;

/**
 * Read the size in the field.
 * @param {HTMLInputElement} input - the field.
 * @returns {number|null} a whole number of pixels from 1, or null when the field holds none.
 */
function sizeOf(input) {
  const value = Number(input.value);
  return Number.isInteger(value) && value >= 1 && value <= CLEAN_MAX ? value : null;
}

/**
 * Count again what the size in the field would remove and say it; the button works only when there is something.
 * @param {Object} view - the dialog: `s`, `input`, `status` and `confirm`.
 * @returns {Object|null} the plan (`cleanPlan`), or null when the size is not valid.
 */
function recount(view) {
  const size = sizeOf(view.input);
  const plan = size === null ? null : cleanPlan(view.s, size);
  let text = t("ui.shapes.clean.size_invalid", { max: CLEAN_MAX });
  if (plan?.waiting) {
    text = t("ui.brush.loading");
  } else if (plan && plan.changes.size === 0) {
    text = t("ui.shapes.clean.nothing");
  } else if (plan) {
    const holes = t("ui.shapes.clean.holes", { count: plan.holes });
    const specks = t("ui.shapes.clean.specks", { count: plan.specks });
    text = t("ui.shapes.clean.found", { holes, specks, masks: t("ui.shapes.clean.masks", { count: plan.changes.size }) });
  }
  view.status.textContent = text;
  if (view.confirm) {
    view.confirm.disabled = !plan || plan.waiting || plan.changes.size === 0;
  }
  return plan;
}

/**
 * Apply the size in the field and keep it for the next time.
 * @param {Object} view - the dialog.
 * @returns {boolean|undefined} false keeps the dialog open (nothing to change).
 */
function apply(view) {
  const plan = recount(view);
  if (!plan || plan.waiting || !applyClean(view.s, plan)) {
    return false;
  }
  writeSetting(SIZE_KEY, String(sizeOf(view.input)));
  return undefined;
}

/**
 * Open Clean up on the selected masks, or on every mask of the image when none is selected.
 * @param {Object} s - the state of the editor.
 * @returns {Object|null} the dialog (`s`, `input`, `status`, `confirm`), or null when the image has no mask.
 */
export function openCleanUp(s) {
  const { masks, selected } = cleanTargets(s);
  if (masks.length === 0) {
    say(s, "ui.shapes.clean.no_mask");
    return null;
  }
  const stored = Number(readSetting(SIZE_KEY, String(CLEAN_DEFAULT)));
  const value = Number.isInteger(stored) && stored >= 1 && stored <= CLEAN_MAX ? stored : CLEAN_DEFAULT;
  const input = el("input", { class: "input", id: "clean-size", type: "number", inputmode: "numeric", min: "1", max: String(CLEAN_MAX), step: "1", value: String(value) });
  const view = { s, input, status: el("p", { class: "clean-count", role: "status" }), confirm: null };
  const scope = t(selected ? "ui.shapes.clean.scope_selected" : "ui.shapes.clean.scope_all", { count: masks.length });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: scope }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: t("ui.shapes.clean.size") }), input),
    view.status,
  );
  const later = new Debounce(() => recount(view), RECOUNT_MS);
  const dialog = openDialog({
    title: t("ui.shapes.clean.title"),
    body,
    initialFocus: "#clean-size",
    onClose: () => later.cancel(),
    actions: [{ label: t("ui.shapes.clean.apply"), kind: "primary", onClick: () => apply(view) }],
  });
  view.confirm = dialog.element.querySelector(".dialog-foot .btn-primary");
  input.addEventListener("input", () => later.run());
  recount(view);
  return view;
}
