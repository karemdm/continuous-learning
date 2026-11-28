/**
 * One-key shortcuts, matched by the physical key (`event.code`) so they work on ABNT2 and every other layout.
 *
 * A shortcut never fires while a text field has the focus, while a dialog is open, or with Ctrl, Alt or
 * Meta held (those belong to the browser and the system). All of them can be turned off (WCAG 2.1.4).
 * The only exception to `event.code` is a binding with `byKey` (the help key): `?` is also matched by its
 * character, because the symbol itself is what people look for and it sits on different keys per layout.
 * @module shell/hotkeys
 */

import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "hotkeys";

/** @type {Array<{codes: string[], shift: boolean, byKey: boolean, label: string, description: Function, handler: Function}>} */
const bindings = [];
let enabled = readSetting(STORAGE_KEY, "on") !== "off";

/**
 * Tell whether the event came from somewhere the user is typing.
 * @param {EventTarget|null} target - where the key was pressed.
 * @returns {boolean} true for inputs, textareas, selects and editable content.
 */
export function isTypingTarget(target) {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  return target.isContentEditable || target.closest("input, textarea, select, [contenteditable]") !== null;
}

/**
 * Register a shortcut.
 * @param {Object} binding - the shortcut.
 * @param {string[]} binding.codes - `event.code` values that trigger it, for example ["Digit1", "Numpad1"].
 * @param {boolean} [binding.shift=false] - whether Shift must be held.
 * @param {boolean} [binding.byKey=false] - also match the typed character equal to `label`.
 * @param {string} binding.label - what to show as the key, for example "1" or "?".
 * @param {Function} binding.description - returns the translated meaning (called each time it is listed).
 * @param {Function} binding.handler - what to do.
 */
export function registerHotkey({ codes, shift = false, byKey = false, label, description, handler }) {
  bindings.push({ codes, shift, byKey, label, description, handler });
}

/**
 * List the registered shortcuts.
 * @returns {Array<{label: string, description: string}>} the key and its translated meaning.
 */
export function listHotkeys() {
  return bindings.map((item) => ({ label: item.label, description: item.description() }));
}

/**
 * Tell whether shortcuts are on.
 * @returns {boolean} true when they are on.
 */
export function hotkeysEnabled() {
  return enabled;
}

/**
 * Turn the shortcuts on or off and remember it.
 * @param {boolean} value - true to turn them on.
 */
export function setHotkeysEnabled(value) {
  enabled = value;
  writeSetting(STORAGE_KEY, value ? "on" : "off");
}

/**
 * Run the shortcut that matches a key press, if any.
 * @param {KeyboardEvent} event - the key press.
 */
function onKeydown(event) {
  if (!enabled || event.defaultPrevented || event.ctrlKey || event.altKey || event.metaKey) {
    return;
  }
  if (isTypingTarget(event.target) || document.querySelector("dialog[open]")) {
    return;
  }
  const match = bindings.find(
    (item) =>
      (item.codes.includes(event.code) && item.shift === event.shiftKey) || (item.byKey && item.label === event.key),
  );
  if (match) {
    event.preventDefault();
    match.handler();
  }
}

/**
 * Start listening for shortcuts.
 */
export function initHotkeys() {
  document.addEventListener("keydown", onKeydown);
}
