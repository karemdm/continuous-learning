/**
 * Dialog to choose the colour of a class: the 12 palette colours (the quick choice), or any colour with the
 * continuous picker behind "More colours" or by typing a `#rrggbb`.
 * The swatches are radio buttons (arrow keys move, the chosen one has a check mark), so it works by keyboard.
 * @module components/color-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { paletteColors } from "./class-chip.js";
import { isHex } from "./color-math.js";
import { createColorPicker } from "./color-picker.js";

/**
 * Open the colour dialog.
 * @param {Object} options - what to show.
 * @param {string} options.title - the (translated) title.
 * @param {string} options.confirm - the (translated) text of the button that keeps the colour.
 * @param {string|null} options.current - the colour to start from, or null for "automatic".
 * @returns {Promise<string|null>} the colour chosen (lower case `#rrggbb`), or null when closed without one.
 */
export function chooseColor({ title, confirm, current }) {
  return new Promise((resolve) => openColorDialog(title, confirm, current, resolve));
}

/**
 * Build the dialog and open it.
 * @param {string} title - the (translated) title.
 * @param {string} confirm - the (translated) text of the button that keeps the colour.
 * @param {string|null} current - the colour to start from, or null for "automatic".
 * @param {Function} resolve - called with the colour kept (or null) when the dialog closes.
 */
function openColorDialog(title, confirm, current, resolve) {
  const s = createState(current);
  const body = el(
    "div",
    { class: "color-dialog" },
    el("p", { class: "field-label", text: t("ui.color.palette") }),
    s.group,
    s.more,
    s.picker.element,
    el("label", { class: "field-label", for: "color-hex", text: t("ui.color.custom") }),
    el("div", { class: "color-custom" }, s.preview, s.hex),
    s.error,
  );
  paint(s);
  openDialog({
    title,
    body,
    initialFocus: '.swatch[tabindex="0"]',
    actions: [{ label: confirm, kind: "primary", onClick: () => confirmColor(s) }],
    onClose: () => resolve(s.result),
  });
}

/**
 * Make the state of the dialog and its controls: the swatches, the field, the preview and the continuous picker.
 * @param {string|null} current - the colour to start from.
 * @returns {Object} the state.
 */
function createState(current) {
  const s = { chosen: current ? current.toLowerCase() : null, result: null, swatches: [] };
  s.group = el("div", { class: "swatches", role: "radiogroup", "aria-label": t("ui.color.palette") });
  s.hex = el("input", {
    id: "color-hex",
    class: "input input-hex",
    type: "text",
    value: s.chosen ?? "",
    placeholder: "#rrggbb",
    maxlength: "7",
    autocomplete: "off",
    spellcheck: "false",
    "aria-describedby": "color-error",
  });
  s.preview = el("span", { class: "color-preview", "aria-hidden": "true" });
  s.error = el("p", { id: "color-error", class: "field-error", role: "alert" });
  s.picker = createColorPicker({ color: s.chosen, onChange: (color) => choose(s, color, false) });
  s.picker.element.id = "color-picker";
  s.picker.element.hidden = true;
  s.more = el("button", { type: "button", class: "btn btn-secondary color-more", "aria-expanded": "false", "aria-controls": "color-picker", text: t("ui.color.more"), onclick: () => toggleMore(s) });
  for (const [index, color] of paletteColors().entries()) {
    // the name first (a colour-blind person cannot tell the swatches apart by sight), the code as extra detail
    const name = `${t(`ui.color.name.${index + 1}`)} (${color})`;
    const swatch = el("button", { type: "button", role: "radio", class: "swatch", style: `--c: ${color}`, "data-color": color, "aria-label": name, title: name, onclick: () => choose(s, color, true) }, icon("check"));
    s.swatches.push(swatch);
    s.group.append(swatch);
  }
  s.group.addEventListener("keydown", (event) => onSwatchKey(s, event));
  s.hex.addEventListener("input", () => onTyped(s));
  s.hex.addEventListener("keydown", onHexKey);
  return s;
}

/**
 * Take a colour from a swatch or from the continuous picker.
 * @param {Object} s - the state of the dialog.
 * @param {string} color - the colour, `#rrggbb`.
 * @param {boolean} movePicker - also move the continuous picker (the colour did not come from it).
 */
function choose(s, color, movePicker) {
  s.chosen = color;
  s.hex.value = color;
  if (movePicker) {
    s.picker.set(color);
  }
  s.hex.removeAttribute("aria-invalid");
  s.error.textContent = "";
  paint(s);
}

/**
 * Show or hide the continuous picker ("More colours").
 * @param {Object} s - the state of the dialog.
 */
function toggleMore(s) {
  const open = s.picker.element.hidden;
  s.picker.element.hidden = !open;
  s.more.setAttribute("aria-expanded", String(open));
  s.more.textContent = open ? t("ui.color.fewer") : t("ui.color.more");
}

/**
 * Move among the swatches with the arrows, choosing the one reached.
 * @param {Object} s - the state of the dialog.
 * @param {KeyboardEvent} event - the key.
 */
function onSwatchKey(s, event) {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
  const index = s.swatches.indexOf(document.activeElement);
  if (step === undefined || index < 0) {
    return;
  }
  event.preventDefault();
  const next = s.swatches[(index + step + s.swatches.length) % s.swatches.length];
  next.focus();
  next.click();
}

/**
 * Take the colour typed in the field once it is a `#rrggbb`.
 * @param {Object} s - the state of the dialog.
 */
function onTyped(s) {
  const text = s.hex.value.trim();
  if (isHex(text)) {
    s.chosen = text.toLowerCase();
    s.picker.set(s.chosen);
    s.hex.removeAttribute("aria-invalid");
    s.error.textContent = "";
  }
  paint(s);
}

/**
 * Keep the colour with Enter in the field.
 * @param {KeyboardEvent} event - the key.
 */
function onHexKey(event) {
  if (event.key === "Enter") {
    event.preventDefault();
    event.target.closest("dialog").querySelector(".btn-primary").click();
  }
}

/**
 * Show the chosen colour in the swatches (roving tab stop), the preview and the field.
 * @param {Object} s - the state of the dialog.
 */
function paint(s) {
  const inPalette = s.swatches.some((swatch) => swatch.dataset.color === s.chosen);
  for (const swatch of s.swatches) {
    const on = swatch.dataset.color === s.chosen;
    swatch.setAttribute("aria-checked", String(on));
    swatch.tabIndex = (inPalette ? on : swatch === s.swatches[0]) ? 0 : -1;
  }
  s.preview.style.setProperty("--c", s.chosen ?? "transparent");
  s.preview.classList.toggle("is-empty", s.chosen === null);
}

/**
 * Keep the colour when it is valid.
 * @param {Object} s - the state of the dialog.
 * @returns {boolean} false (keeps the dialog open) when the typed colour is not a `#rrggbb` or none is chosen.
 */
function confirmColor(s) {
  const text = s.hex.value.trim();
  if (text !== "" && !isHex(text)) {
    s.error.textContent = t("error.invalid_color", { value: text });
    s.hex.setAttribute("aria-invalid", "true");
    s.hex.focus();
    return false;
  }
  if (s.chosen === null) {
    s.error.textContent = t("ui.color.pick_one");
    return false;
  }
  s.result = s.chosen;
  return true;
}
