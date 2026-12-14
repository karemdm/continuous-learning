/**
 * One-key shortcuts, matched by the physical key (`event.code`) so they work on ABNT2 and every other layout.
 *
 * A shortcut never fires while a text field has the focus or while a dialog is open, and not with Ctrl, Alt or
 * Meta held (those belong to the browser and the system) unless the binding asks for `mod` (Ctrl or Command,
 * for example Undo). All of them can be turned off (WCAG 2.1.4).
 * The only exception to `event.code` is a binding with `byKey` (the help key, the search key): `?` and `/` are
 * also matched by their character, because the symbol itself is what people look for and it sits on different
 * keys per layout. A binding with `after` is a two-key sequence (`g` then `d`): the first key arms it for a
 * moment and the next one runs it; any other key disarms it. When a page shortcut also uses the first key (on Label
 * every letter starts the class search), that shortcut waits for the next key: if it completes the sequence the
 * sequence runs, else (or after a moment) the page shortcut runs with the first key and the second key is typed after it. A page can add shortcuts of its own with `registerScopedHotkeys`; they are listed in the
 * help and win over the global ones (on the Label screen the digits label instead of opening an area), and
 * they go away when the page is left.
 * @module shell/hotkeys
 */

import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "hotkeys";

const CHORD_MS = 1500;

/** @type {Array<{id: string|null, title: Function|null, codes: string[], shift: boolean, byKey: boolean, mod: boolean, match: Function|null, after: string|null, label: string, description: Function, handler: Function}>} */
const bindings = [];
/** @type {Array<Object>} shortcuts of the page on screen (same shape as `bindings`) */
let scoped = [];
let enabled = readSetting(STORAGE_KEY, "on") !== "off";
let armedUntil = 0;  // when a sequence was started by its first key, until when the second key counts
/** @type {{item: Object, event: KeyboardEvent, timer: number}|null} a page shortcut held back because its key also starts a sequence */
let pending = null;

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
 * @param {string} [binding.id] - the name of the command ("go.data"); a binding with an id is listed in the command
 *   palette. Without keys (`label` empty) it is a command of the palette alone, left out of the shortcuts list.
 * @param {Function} [binding.title] - the name in the palette when the shortcuts list needs other words ("Show this list"
 *   there, "Keyboard shortcuts" in the palette); default: `description`.
 * @param {string[]} [binding.codes] - `event.code` values that trigger it, for example ["Digit1", "Numpad1"].
 * @param {boolean} [binding.shift=false] - whether Shift must be held.
 * @param {boolean} [binding.byKey=false] - also match the typed character equal to `label`.
 * @param {boolean} [binding.mod=false] - require Ctrl or Command (and refuse the key without it).
 * @param {Function} [binding.match] - instead of `codes`: gets the event and says whether it is this shortcut.
 * @param {string} [binding.after] - the `event.code` of the first key of a sequence (for example "KeyG"); `codes`
 *   then name the second key.
 * @param {string} binding.label - what to show as the key, for example "1" or "?".
 * @param {Function} binding.description - returns the translated meaning (called each time it is listed).
 * @param {Function} binding.handler - what to do; gets the key event.
 * @returns {Object} the normalised binding.
 */
function makeBinding({ id = null, title = null, codes = [], shift = false, byKey = false, mod = false, match = null, after = null, label, description, handler }) {
  return { id, title, codes, shift, byKey, mod, match, after, label, description, handler };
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
  return [...scoped, ...bindings.filter((item) => !isShadowed(item))]
    .filter((item) => item.label !== "")
    .map((item) => ({ label: item.label, description: item.description() }));
}

/**
 * List the commands of the page on screen for the command palette: every binding that has an `id` (the page's own
 * and the global ones it does not take over), with its keys and what it does.
 * @returns {Array<{id: string, title: string, keys: string, run: Function}>} the translated title, the keys (empty
 *   when the command has none) and a function that runs it.
 */
export function listCommands() {
  return [...scoped, ...bindings.filter((item) => !isShadowed(item))]
    .filter((item) => item.id !== null)
    .map((item) => ({ id: item.id, title: (item.title ?? item.description)(), keys: item.label, run: () => item.handler(null) }));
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
 * Tell whether a key press could be the first key of a sequence.
 * @param {KeyboardEvent} event - the key press.
 * @returns {boolean} true for a plain key (no Shift, Ctrl or Meta) that some sequence starts with.
 */
function startsSequence(event) {
  return !event.shiftKey && !event.ctrlKey && !event.metaKey && bindings.some((item) => item.after === event.code);
}

/**
 * Finish a page shortcut that was held back: run it with its own key, and when it moved the cursor into a text field
 * type the key that came after it there (that key never reached the field).
 * @param {{item: Object, event: KeyboardEvent}} held - the held shortcut and the key press it was held for.
 * @param {KeyboardEvent|null} next - the key press that came next, or null when time ran out.
 */
function releasePending(held, next) {
  held.item.handler(held.event);
  const field = document.activeElement;
  if (next && next.key.length === 1 && !next.ctrlKey && !next.metaKey && field instanceof HTMLInputElement && isTypingTarget(field)) {
    next.preventDefault();
    field.value += next.key;
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }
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
  if (pending !== null) {
    const held = pending;
    pending = null;
    window.clearTimeout(held.timer);
    const second = bindings.find((item) => item.after === held.event.code && matches(item, event));
    if (second) {
      event.preventDefault();
      second.handler(event);
      return;
    }
    releasePending(held, event);
    if (event.defaultPrevented) {
      return;
    }
  }
  const sequence = Date.now() < armedUntil;
  armedUntil = 0;
  const all = [...scoped, ...bindings];
  const match = all.find((item) => (item.after === null || sequence) && matches(item, event));
  if (match && !sequence && match.after === null && startsSequence(event)) {
    event.preventDefault();
    const held = { item: match, event, timer: 0 };
    held.timer = window.setTimeout(() => {
      pending = null;
      releasePending(held, null);
    }, CHORD_MS);
    pending = held;
  } else if (match) {
    event.preventDefault();
    match.handler(event);
  } else if (!event.shiftKey && !event.ctrlKey && !event.metaKey && all.some((item) => item.after === event.code && !sequence)) {
    event.preventDefault();
    armedUntil = Date.now() + CHORD_MS;
  }
}

/**
 * Start listening for shortcuts.
 */
export function initHotkeys() {
  document.addEventListener("keydown", onKeydown);
}
