/**
 * The "Adjust the view" panel of the Label image: brightness, contrast and gamma sliders with a button that goes
 * back to the original, and a small badge on the image that says the view is adjusted (so a person never forgets
 * the picture is not as the camera made it). The values are kept per project in the browser and change only how
 * the image is drawn, never the file. It is not a modal dialog (the image stays usable behind it) but it has the
 * usual visible Close and closes with Esc.
 * @module components/image-tune
 */

import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { LIMITS, ORIGINAL, isOriginal, readTune, writeTune } from "../shell/image-tune.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";

const NAMES = ["brightness", "contrast", "gamma"];

/**
 * Format a value for the screen.
 * @param {string} name - the value.
 * @param {number} value - its number.
 * @returns {string} for example "130%" or "1.45" ("1,45" in Portuguese).
 */
function show(name, value) {
  return name === "gamma" ? formatDecimal(value, 2) : `${formatNumber(value)}%`;
}

/**
 * Create the panel and the badge.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project whose values are kept.
 * @param {Function} options.onChange - called with the values (or null for the original) whenever they change.
 * @param {Function} [options.onToggle] - called with true or false when the panel opens or closes.
 * @returns {Object} `element` (the panel), `badge` (the button on the image), `open`, `close`, `toggle`,
 *   `isOpen`, `reset`, `isAdjusted` and `refresh()`.
 */
export function createImageTune({ projectId, onChange, onToggle = () => {} }) {
  let tune = readTune(projectId);
  const inputs = new Map();
  const outputs = new Map();
  const labels = new Map();
  const reset = el("button", { type: "button", class: "btn btn-secondary", onclick: () => resetAll() });
  const close = el("button", { type: "button", class: "btn btn-secondary btn-icon", onclick: () => setOpen(false) }, icon("close"));
  const title = el("h3", { class: "tune-title", id: "tune-title" });
  const note = el("p", { class: "muted tune-note" });
  const rows = NAMES.map((name) => {
    const { min, max, step } = LIMITS[name];
    const input = el("input", { type: "range", class: "tune-range", id: `tune-${name}`, min, max, step, value: tune[name] });
    const output = el("output", { class: "tune-value", for: `tune-${name}` });
    const label = el("label", { class: "tune-label", for: `tune-${name}` });
    input.addEventListener("input", () => {
      tune = { ...tune, [name]: Number(input.value) };
      apply();
    });
    inputs.set(name, input);
    outputs.set(name, output);
    labels.set(name, label);
    return el("div", { class: "tune-row" }, el("div", { class: "tune-head" }, label, output), input);
  });
  const element = el(
    "section",
    { class: "tune", hidden: true, "aria-labelledby": "tune-title" },
    el("div", { class: "tune-bar" }, title, close),
    note,
    ...rows,
    el("div", { class: "tune-actions" }, reset),
  );
  const badge = el("button", { type: "button", class: "tune-badge", hidden: true, onclick: () => resetAll() });

  /**
   * Draw the texts and the values.
   */
  function paint() {
    title.textContent = t("ui.label.tune.title");
    note.textContent = t("ui.label.tune.note");
    close.setAttribute("aria-label", t("ui.close"));
    close.title = t("ui.close");
    reset.textContent = t("ui.label.tune.reset");
    reset.disabled = isOriginal(tune);
    badge.textContent = t("ui.label.tune.badge");
    badge.hidden = isOriginal(tune);
    labels.get("brightness").textContent = t("ui.label.tune.brightness");
    labels.get("contrast").textContent = t("ui.label.tune.contrast");
    labels.get("gamma").textContent = t("ui.label.tune.gamma");
    for (const name of NAMES) {
      outputs.get(name).textContent = show(name, tune[name]);
      inputs.get(name).value = String(tune[name]);
    }
  }

  /**
   * Draw, keep and tell the page the values.
   */
  function apply() {
    writeTune(projectId, tune);
    paint();
    onChange(isOriginal(tune) ? null : tune);
  }

  /**
   * Go back to the original image.
   */
  function resetAll() {
    tune = { ...ORIGINAL };
    apply();
  }

  /**
   * Open or close the panel.
   * @param {boolean} open - true to open.
   */
  function setOpen(open) {
    element.hidden = !open;
    onToggle(open);
    if (open) {
      inputs.get("brightness").focus();
    }
  }

  element.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      setOpen(false);
    }
  });
  badge.addEventListener("pointerdown", (event) => event.stopPropagation());

  paint();
  onChange(isOriginal(tune) ? null : tune);
  return {
    element,
    badge,
    open: () => setOpen(true),
    close: () => setOpen(false),
    toggle: () => setOpen(element.hidden),
    isOpen: () => !element.hidden,
    reset: resetAll,
    isAdjusted: () => !isOriginal(tune),
    refresh: paint,
  };
}
