/**
 * One-key shortcuts, matched by the physical key (`event.code`) so they work on ABNT2 and every other layout.
 *
 * A shortcut never fires while a text field has the focus or while a dialog is open, and not with Ctrl, Alt or
 * Meta held (those belong to the browser and the system) unless the binding asks for `mod` (Ctrl or Command,
 * for example Undo). All of them can be turned off (WCAG 2.1.4).
 * The only exception to `event.code` is a binding with `byKey` (the help key, the search key): `?` and `/` are
 * also matched by their character, because the symbol itself is what people look for and it sits on different
 * keys per layout. A page can add shortcuts of its own with `registerScopedHotkeys`; they are listed in the
 * help and win over the global ones (on the Label screen the digits label instead of opening an area), and
 * they go away when the page is left.
 * @module shell/hotkeys
 */

import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "hotkeys";

/** @type {Array<{codes: string[], shift: boolean, byKey: boolean, mod: boolean, match: Function|null, label: string, description: Function, handler: Function}>} */
const bindings = [];
/** @type {Array<Object>} shortcuts of the page on screen (same shape as `bindings`) */
let scoped = [];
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
 * Fill in the defaults of a shortcut.
 * @param {Object} binding - the shortcut.
 * @param {string[]} [binding.codes] - `event.code` values that trigger it, for example ["Digit1", "Numpad1"].
 * @param {boolean} [binding.shift=false] - whether Shift must be held.
 * @param {boolean} [binding.byKey=false] - also match the typed character equal to `label`.
 * @param {boolean} [binding.mod=false] - require Ctrl or Command (and refuse the key without it).
 * @param {Function} [binding.match] - instead of `codes`: gets the event and says whether it is this shortcut.
 * @param {string} binding.label - what to show as the key, for example "1" or "?".
 * @param {Function} binding.description - returns the translated meaning (called each time it is listed).
 * @param {Function} binding.handler - what to do; gets the key event.
 * @returns {Object} the normalised binding.
 */
function makeBinding({ codes = [], shift = false, byKey = false, mod = false, match = null, label, description, handler }) {
  return { codes, shift, byKey, mod, match, label, description, handler };
}

/**
 * Register a shortcut of the whole app (a page's own go through `registerScopedHotkeys`).
 * @param {Object} binding - the shortcut: `codes`, `shift`, `byKey`, `mod`, `match`, `label`, `description`
 *   and `handler`, as for `makeBinding`.
 */
export function registerHotkey(binding) {
  bindings.push(makeBinding(binding));
}

/**
 * Register the shortcuts of one page; they are removed when the signal aborts, so leaving the page frees the keys.
 * @param {Object[]} list - shortcuts, as for `registerHotkey`.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 */
export function registerScopedHotkeys(list, signal) {
  const mine = list.map(makeBinding);
  scoped = [...scoped, ...mine];
  signal.addEventListener("abort", () => {
    scoped = scoped.filter((item) => !mine.includes(item));
  }, { once: true });
}

/**
 * Tell whether a shortcut of the page on screen takes the keys of a global one (so the global one does nothing here).
 * @param {Object} item - a global binding.
 * @returns {boolean} true when every key of the binding is taken by a shortcut of the page.
 */
function isShadowed(item) {
  if (item.match || item.codes.length === 0) {
    return false;
  }
  return item.codes.every((code) => {
    const pressed = /** @type {KeyboardEvent} */ ({ code, key: "", shiftKey: item.shift, ctrlKey: item.mod, metaKey: false, altKey: false });
    return scoped.some((mine) => matches(mine, pressed));
  });
}

/**
 * List the shortcuts that work on the page on screen: the page's own and the global ones it does not take over
 * (on the Label screen the digits label, so "1 Go to Projects" is not listed there).
 * @returns {Array<{label: string, description: string}>} the key and its translated meaning.
 */
export function listHotkeys() {
  return [...scoped, ...bindings.filter((item) => !isShadowed(item))].map((item) => ({ label: item.label, description: item.description() }));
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
 * Tell whether a key press is a shortcut.
 * @param {Object} item - the binding.
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true when the binding is meant by this key press.
 */
function matches(item, event) {
  if (item.mod !== (event.ctrlKey || event.metaKey)) {
    return false;
  }
  if (item.match) {
    return item.match(event);
  }
  return (item.codes.includes(event.code) && item.shift === event.shiftKey) || (item.byKey && item.label === event.key);
}

/**
 * Run the shortcut that matches a key press, if any (the page's own first).
 * @param {KeyboardEvent} event - the key press.
 */
function onKeydown(event) {
  if (!enabled || event.defaultPrevented || event.altKey) {
    return;
  }
  if (isTypingTarget(event.target) || document.querySelector("dialog[open]")) {
    return;
  }
  const match = [...scoped, ...bindings].find((item) => matches(item, event));
  if (match) {
    event.preventDefault();
    match.handler(event);
  }
}

/**
 * Start listening for shortcuts.
 */
export function initHotkeys() {
  document.addEventListener("keydown", onKeydown);
}
