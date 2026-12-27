/**
 * The image navigation of the Label bottom bar: First, Previous, the position field ("3 / 15"), Next and Last.
 * Typing a number in the field and pressing Enter opens that image and gives the keys back to the image; Esc or
 * leaving the field puts the current position back. Shared by the screen of classification and the screen of boxes and shapes.
 * @module components/label/label-goto
 */

import { formatNumber } from "../../shell/format.js";

/**
 * Wire First, Last and the position field to the queue (Previous and Next are wired by each screen).
 * @param {Function} find - gets an element of the screen from a selector.
 * @param {Object} queue - the queue of the screen (`createLabelQueue`).
 */
export function wireGoto(find, queue) {
  find("#label-first").addEventListener("click", () => queue.goTo(0));
  find("#label-last").addEventListener("click", () => queue.goTo(Infinity));
  const field = find("#label-goto");
  field.addEventListener("input", () => { field.dataset.editing = "true"; });
  field.addEventListener("keydown", (event) => onFieldKey(field, queue, event));
  field.addEventListener("focus", () => field.select());
  field.addEventListener("blur", () => restore(field, queue));
}

/**
 * Show the position and enable First and Last.
 * @param {Function} find - gets an element of the screen from a selector.
 * @param {number} index - the position of the current image, -1 without one.
 * @param {number} total - how many images the list has.
 */
export function paintGoto(find, index, total) {
  const field = find("#label-goto");
  if (field.dataset.editing !== "true") {  // never over a number being typed
    field.value = index < 0 ? "" : String(index + 1);
  }
  field.disabled = total === 0;
  field.style.setProperty("--digits", String(Math.max(1, String(total).length)));
  find("#label-goto-total").textContent = formatNumber(total);
  find("#label-first").disabled = index <= 0;
  find("#label-last").disabled = index < 0 || index >= total - 1;
}

/**
 * Read the typed position: a whole number from 1, or null.
 * @param {string} text - what is in the field.
 * @returns {number|null} the position counted from 0, or null when it is not a number.
 */
export function typedIndex(text) {
  const digits = text.trim();
  return /^\d+$/.test(digits) && Number(digits) >= 1 ? Number(digits) - 1 : null;
}

/**
 * Enter opens the typed image (kept inside the list); Esc puts the current position back.
 * @param {HTMLInputElement} field - the position field.
 * @param {Object} queue - the queue of the screen.
 * @param {KeyboardEvent} event - the key.
 */
function onFieldKey(field, queue, event) {
  if (event.key === "Enter") {
    event.preventDefault();
    event.stopPropagation();
    const index = typedIndex(field.value);
    restore(field, queue);
    if (index !== null) {
      queue.goTo(index).then(() => restore(field, queue));
    }
    field.blur();  // the keys label the opened image again, never type into the field
  } else if (event.key === "Escape") {
    event.stopPropagation();
    restore(field, queue);
    field.blur();
  }
}

/**
 * Put the position of the current image back in the field (the typing is over).
 * @param {HTMLInputElement} field - the position field.
 * @param {Object} queue - the queue of the screen.
 */
function restore(field, queue) {
  const index = queue.index();
  delete field.dataset.editing;
  field.value = index < 0 ? "" : String(index + 1);
}
