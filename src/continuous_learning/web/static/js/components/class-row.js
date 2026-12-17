/**
 * One row of the class list, 36 px high: grip to drag, colour swatch (click to change it), name (click to rename in
 * place), its description under the name, the number of images and the buttons describe, move up, move down and
 * delete. Every action has a button, so nothing depends on dragging.
 * @module components/class-row
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classSwatch } from "./class-chip.js";

/**
 * Build a small icon button.
 * @param {string} name - the icon name (see `shell/icons.js`).
 * @param {string} label - the (translated) accessible name, also shown as the tooltip.
 * @param {Function} onClick - what the button does.
 * @param {string} [extra] - extra CSS classes.
 * @returns {HTMLButtonElement} the button.
 */
function iconButton(name, label, onClick, extra = "btn-ghost") {
  return el(
    "button",
    { type: "button", class: `btn btn-icon btn-sm ${extra}`, "aria-label": label, title: label, onclick: onClick },
    icon(name),
  );
}

/**
 * Build the line under the name that shows the description of a class (nothing without one).
 * @param {{description?: string}} item - the class.
 * @returns {HTMLElement|string} the line, or an empty text.
 */
function descriptionLine(item) {
  return item.description ? el("span", { class: "class-hint class-description", text: item.description }) : "";
}

/**
 * Build the button that opens the description of a class.
 * @param {{name: string}} item - the class.
 * @param {Object} handlers - what the controls do (only `describe` is used).
 * @returns {HTMLButtonElement} the button.
 */
function describeButton(item, handlers) {
  return iconButton("info", t("ui.class.describe", { name: item.name }), () => handlers.describe(item));
}

/**
 * Build the row of the reserved class (Normal of the anomaly type): a lock instead of the grip, a name that does not
 * edit, and no move or delete buttons. The colour can still change.
 * @param {{id: string, name: string, color: string}} item - the class.
 * @param {number} images - how many images have the class.
 * @param {Object} handlers - what the controls do (only `recolor` and `describe` are used).
 * @returns {HTMLLIElement} the row.
 */
function reservedRow(item, images, handlers) {
  const colorLabel = t("ui.class.recolor", { name: item.name });
  const hint = t("ui.class.reserved_hint");
  return el(
    "li",
    { class: "class-row is-reserved", "data-class": item.id, style: `--c: ${item.color}` },
    el("span", { class: "class-lock", title: hint, role: "img", "aria-label": hint }, icon("lock")),
    el(
      "button",
      { type: "button", class: "class-color", "aria-label": colorLabel, title: `${colorLabel} (${item.color})`, onclick: () => handlers.recolor(item) },
      classSwatch(item, "class-swatch-lg"),
    ),
    el(
      "div",
      { class: "class-name-wrap" },
      el("span", { class: "class-name class-name-fixed", text: item.name }),
      el("span", { class: "class-hint", text: hint }),
      descriptionLine(item),
    ),
    el("span", { class: "class-images", text: images === null ? "–" : formatNumber(images) }),
    el("div", { class: "class-actions" }, describeButton(item, handlers)),
  );
}

/**
 * Put the name back as text.
 * @param {Object} e - the edit: `nameWrap`, `nameButton`, `description` and `finished`.
 */
function finishEdit(e) {
  e.finished = true;
  e.nameWrap.replaceChildren(e.nameButton, e.description);
  e.nameButton.focus();
}

/**
 * Send the new name unless it did not change.
 * @param {Object} e - the edit: `item`, `handlers`, `input`, `error`, `busy` and `finished` (see `startEdit`).
 * @returns {Promise<void>} resolves when saved or refused.
 */
async function saveEdit(e) {
  if (e.busy || e.finished) {
    return;
  }
  if (e.input.value.trim() === e.item.name) {
    finishEdit(e);
    return;
  }
  e.busy = true;
  const problem = await e.handlers.rename(e.item, e.input.value);
  e.busy = false;
  if (problem === null) {
    e.finished = true;  // the panel redraws the row; leaving the removed field must not save again
  } else {
    e.error.textContent = problem;
    e.input.setAttribute("aria-invalid", "true");
    e.input.focus();
  }
}

/**
 * Replace the name by a field: Enter or leaving it saves, Esc gives up.
 * @param {{item: Object, handlers: Object, nameWrap: HTMLElement, nameButton: HTMLElement, description: HTMLElement}} row -
 *   the row being edited.
 */
function startEdit(row) {
  const { item } = row;
  const input = el("input", {
    class: "input class-name-input",
    type: "text",
    value: item.name,
    "aria-label": t("ui.class.rename_field", { name: item.name }),
    autocomplete: "off",
  });
  const error = el("p", { class: "field-error", role: "alert" });
  const e = { ...row, input, error, busy: false, finished: false };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      saveEdit(e);
    } else if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      finishEdit(e);
    }
  });
  input.addEventListener("blur", () => saveEdit(e));
  row.nameWrap.replaceChildren(input, error);
  input.focus();
  input.select();
}

/**
 * Build the row of a class.
 * @param {{id: string, name: string, color: string, reserved?: boolean}} item - the class.
 * @param {number} index - its position, starting at 0.
 * @param {number} total - how many classes the project has.
 * @param {number} images - how many images have the class.
 * @param {Object} handlers - what the controls do.
 * @param {Function} handlers.rename - `(item, name) => Promise<string|null>`: saves the name; resolves null when
 *   saved, or the translated error text when refused.
 * @param {Function} handlers.recolor - `(item) => void`: opens the colour dialog.
 * @param {Function} handlers.describe - `(item) => void`: opens the dialog of the description.
 * @param {Function} handlers.move - `(item, delta) => void`: moves it up (-1) or down (1).
 * @param {Function} handlers.remove - `(item) => void`: opens the confirmation to delete it.
 * @param {boolean} [handlers.firstReserved] - true when the first class is reserved, so nothing moves above it.
 * @returns {HTMLLIElement} the row.
 */
export function classRow(item, index, total, images, handlers) {
  if (item.reserved) {
    return reservedRow(item, images, handlers);
  }
  const nameWrap = el("div", { class: "class-name-wrap" });
  const row = { item, handlers, nameWrap, nameButton: null, description: descriptionLine(item) };
  const renameLabel = t("ui.class.rename", { name: item.name });
  const nameButton = el("button", {
    type: "button",
    class: "class-name",
    title: renameLabel,
    "aria-label": renameLabel,
    text: item.name,
    onclick: () => startEdit(row),
  });
  row.nameButton = nameButton;
  nameWrap.append(nameButton, row.description);

  const colorLabel = t("ui.class.recolor", { name: item.name });
  const up = iconButton("up", t("ui.class.move_up", { name: item.name }), () => handlers.move(item, -1));
  const down = iconButton("down", t("ui.class.move_down", { name: item.name }), () => handlers.move(item, 1));
  up.dataset.move = "up";
  down.dataset.move = "down";
  up.disabled = index === 0 || (index === 1 && handlers.firstReserved === true);
  down.disabled = index === total - 1;

  return el(
    "li",
    { class: "class-row", "data-class": item.id, style: `--c: ${item.color}` },
    el("span", { class: "class-grip", "aria-hidden": "true", title: t("ui.class.drag") }, icon("grip")),
    el(
      "button",
      { type: "button", class: "class-color", "aria-label": colorLabel, title: `${colorLabel} (${item.color})`, onclick: () => handlers.recolor(item) },
      classSwatch(item, "class-swatch-lg"),
    ),
    nameWrap,
    el("span", { class: "class-images", text: images === null ? "–" : formatNumber(images) }),
    el(
      "div",
      { class: "class-actions" },
      describeButton(item, handlers),
      up,
      down,
      iconButton("trash", t("ui.class.delete", { name: item.name }), () => handlers.remove(item), "btn-ghost btn-ghost-danger"),
    ),
  );
}
