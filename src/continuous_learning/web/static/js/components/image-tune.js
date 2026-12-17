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
 * Do nothing (the default of `onToggle`).
 */
function noop() {}

/**
 * Draw the texts and the values.
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  s.title.textContent = t("ui.label.tune.title");
  s.note.textContent = t("ui.label.tune.note");
  s.close.setAttribute("aria-label", t("ui.close"));
  s.close.title = t("ui.close");
  s.reset.textContent = t("ui.label.tune.reset");
  s.reset.disabled = isOriginal(s.tune);
  s.badge.textContent = t("ui.label.tune.badge");
  s.badge.hidden = isOriginal(s.tune);
  s.labels.get("brightness").textContent = t("ui.label.tune.brightness");
  s.labels.get("contrast").textContent = t("ui.label.tune.contrast");
  s.labels.get("gamma").textContent = t("ui.label.tune.gamma");
  for (const name of NAMES) {
    s.outputs.get(name).textContent = show(name, s.tune[name]);
    s.inputs.get(name).value = String(s.tune[name]);
  }
}

/**
 * Draw, keep and tell the page the values.
 * @param {Object} s - the state of the panel.
 */
function apply(s) {
  writeTune(s.projectId, s.tune);
  paint(s);
  s.onChange(isOriginal(s.tune) ? null : s.tune);
}

/**
 * Go back to the original image.
 * @param {Object} s - the state of the panel.
 */
function resetAll(s) {
  s.tune = { ...ORIGINAL };
  apply(s);
}

/**
 * Open or close the panel.
 * @param {Object} s - the state of the panel.
 * @param {boolean} open - true to open.
 */
function setOpen(s, open) {
  s.element.hidden = !open;
  s.onToggle(open);
  if (open) {
    s.inputs.get("brightness").focus();
  }
}

/**
 * Create the slider of one value, kept in the maps of the state.
 * @param {Object} s - the state of the panel.
 * @param {string} name - the value.
 * @returns {HTMLElement} the row: its label, its value and the slider.
 */
function tuneRow(s, name) {
  const { min, max, step } = LIMITS[name];
  const id = `tune-${name}`;
  const input = el("input", { type: "range", class: "tune-range", id, min, max, step, value: s.tune[name] });
  const output = el("output", { class: "tune-value", for: id });
  const label = el("label", { class: "tune-label", for: id });
  input.addEventListener("input", () => {
    s.tune = { ...s.tune, [name]: Number(input.value) };
    apply(s);
  });
  s.inputs.set(name, input);
  s.outputs.set(name, output);
  s.labels.set(name, label);
  return el("div", { class: "tune-row" }, el("div", { class: "tune-head" }, label, output), input);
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
export function createImageTune({ projectId, onChange, onToggle = noop }) {
  const s = {
    projectId,
    onChange,
    onToggle,
    tune: readTune(projectId),
    inputs: new Map(),
    outputs: new Map(),
    labels: new Map(),
  };
  s.reset = el("button", { type: "button", class: "btn btn-secondary", onclick: () => resetAll(s) });
  const closeClass = "btn btn-secondary btn-icon";
  s.close = el("button", { type: "button", class: closeClass, onclick: () => setOpen(s, false) }, icon("close"));
  s.title = el("h3", { class: "tune-title", id: "tune-title" });
  s.note = el("p", { class: "muted tune-note" });
  const rows = NAMES.map((name) => tuneRow(s, name));
  s.element = el(
    "section",
    { class: "tune", hidden: true, "aria-labelledby": "tune-title" },
    el("div", { class: "tune-bar" }, s.title, s.close),
    s.note,
    ...rows,
    el("div", { class: "tune-actions" }, s.reset),
  );
  s.badge = el("button", { type: "button", class: "tune-badge", hidden: true, onclick: () => resetAll(s) });
  s.element.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      setOpen(s, false);
    }
  });
  s.badge.addEventListener("pointerdown", (event) => event.stopPropagation());

  paint(s);
  onChange(isOriginal(s.tune) ? null : s.tune);
  return {
    element: s.element,
    badge: s.badge,
    open: () => setOpen(s, true),
    close: () => setOpen(s, false),
    toggle: () => setOpen(s, s.element.hidden),
    isOpen: () => !s.element.hidden,
    reset: () => resetAll(s),
    isAdjusted: () => !isOriginal(s.tune),
    refresh: () => paint(s),
  };
}
