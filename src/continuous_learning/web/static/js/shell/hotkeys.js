/**
 * One-key shortcuts, matched by the physical key (`event.code`) so they work on ABNT2 and every other layout.
 *
 * A shortcut never fires while a text field has the focus or while a dialog is open, and not with Ctrl, Alt or
 * Meta held (those belong to the browser and the system) unless the binding asks for `mod` (Ctrl or Command,
 * for example Undo) or `alt` (Alt, for example the jobs running now). All of them can be turned off (WCAG 2.1.4).
 * The only exception to `event.code` is a binding with `byKey` (the help key, the search key): `?` and `/` are
 * also matched by their character, because the symbol itself is what people look for and it sits on different
 * keys per layout. A binding with `after` is a two-key sequence (`g` then `d`): the first key arms it for a
 * moment and the next one runs it; any other key disarms it. When a page shortcut also uses the first key (on Label
 * every letter starts the class search), that shortcut waits for the next key: if it completes the sequence the
 * sequence runs, else (or after a moment) the page shortcut runs with the first key and the second key is typed after it. A page can add shortcuts of its own with `registerScopedHotkeys`; they are listed in the
 * help and win over the global ones (on the Label screen the digits label instead of opening an area), and
 * they go away when the page is left.
 * A shortcut with an `id` and one key can be remapped (Settings > Shortcuts): the new key is the physical key
 * (`event.code`), with Shift as it was pressed, and is kept in the browser; Ctrl / ⌘ and the first key of a
 * sequence stay as they were, and so does Alt. `declareHotkeys` makes the shortcuts of a page known to Settings
 * before the page has been opened, and `findConflict` says which other command already has a key.
 * A part of a page that answers its own keys while it has the focus (the Curation map, the errors of a version, Compare,
 * the sample of a batch, which sits in a dialog, and the keys held down) declares them with a `scope` and asks
 * `isHotkey` whether a key press is one of them: the same physical key, remapped key, Shift and modifier rules.
 * Keys of two different scopes never clash; a scoped key clashes with the shortcuts of the whole app.
 * @module shell/hotkeys
 */

import { findPageKey } from "./key-catalog.js";
import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "hotkeys";

const KEYMAP_KEY = "keymap";

const CHORD_MS = 1500;

/** Keys that cannot be given to a command: they leave a field, move the focus or confirm. */
export const RESERVED_CODES = new Set(["Escape", "Tab", "Enter", "NumpadEnter", "Space"]);
const SYMBOLS = { Slash: "/", Comma: ",", Period: ".", Minus: "-", Equal: "=", Semicolon: ";", Quote: "'", Backquote: "`", BracketLeft: "[", BracketRight: "]", Backslash: "\\", ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓" };

/** @type {Array<{id: string|null, title: Function|null, codes: string[], shift: boolean, byKey: boolean, mod: boolean, match: Function|null, after: string|null, label: string, description: Function, handler: Function}>} */
const bindings = [];
/** @type {Array<Object>} shortcuts of the page on screen (same shape as `bindings`) */
let scoped = [];
/** @type {Map<string, Object>} the remappable shortcuts seen so far, by id: their default keys and their meaning */
const known = new Map();
/** @type {Object<string, {code: string, shift: (boolean|null)}>} the keys the person chose, by id (`shift` null: as the default) */
let keymap = readKeymap();
let enabled = readSetting(STORAGE_KEY, "on") !== "off";
let armedUntil = 0;  // when a sequence was started by its first key, until when the second key counts
/** @type {{item: Object, event: KeyboardEvent, timer: number}|null} a page shortcut held back because its key also starts a sequence */
let pending = null;

/**
 * Read one saved key: an `event.code` (Shift as the default of the shortcut) or `{code, shift}`.
 * @param {*} value - what the browser kept for one shortcut.
 * @returns {{code: string, shift: (boolean|null)}|null} the key, or null when it is not usable.
 */
function savedKey(value) {
  const key = typeof value === "string" ? { code: value, shift: null } : value;
  if (typeof key?.code !== "string" || RESERVED_CODES.has(key.code) || ![true, false, null].includes(key.shift ?? null)) {
    return null;
  }
  return { code: key.code, shift: key.shift ?? null };
}

/**
 * Write the keys the person chose as the browser keeps them (a key with Shift as the default is its code alone).
 * @returns {string} the JSON text.
 */
function keymapText() {
  return JSON.stringify(Object.fromEntries(Object.entries(keymap).map(([id, key]) => [id, key.shift === null ? key.code : key])));
}

/**
 * Read the keys the person chose from the browser.
 * @returns {Object<string, {code: string, shift: (boolean|null)}>} id to key; empty when nothing is saved or the saved
 *   text is not usable.
 */
function readKeymap() {
  try {
    const saved = JSON.parse(readSetting(KEYMAP_KEY, "{}"));
    return Object.fromEntries(Object.entries(saved).map(([id, value]) => [id, savedKey(value)]).filter(([id, key]) => key !== null && id !== ""));
  } catch (error) {
    return {};
  }
}

/**
 * Name a physical key for people.
 * @param {string} code - an `event.code`, for example "KeyD", "Digit1" or "Slash".
 * @returns {string} "D", "1", "/".
 */
function keyName(code) {
  return SYMBOLS[code] ?? code.replace(/^(Key|Digit|Numpad)/, "");
}

/**
 * Write the label of a binding from its keys.
 * @param {{codes: string[], shift: boolean, mod: boolean, alt?: boolean, after: string|null}} item - the binding.
 * @returns {string} for example "Shift + D", "Ctrl / ⌘ + K", "g d" or "g F4" (a sequence: a letter in lower case, as
 *   it is typed, a named key as it is written on it).
 */
function labelFor({ codes, shift, mod, alt = false, after }) {
  const name = keyName(codes[0]);
  if (after !== null) {
    return `${keyName(after).toLowerCase()} ${shift ? "Shift + " : ""}${name.length === 1 ? name.toLowerCase() : name}`;
  }
  return `${mod ? "Ctrl / ⌘ + " : ""}${alt ? "Alt + " : ""}${shift ? "Shift + " : ""}${name}`;
}

/**
 * Tell whether a binding can be remapped: it has an id, one key and no matching function.
 * @param {Object} item - a binding.
 * @returns {boolean} true when Settings may change its key.
 */
function isRemappable(item) {
  return item.id !== null && item.match === null && item.codes.length === 1 && item.label !== "";
}

/**
 * Give a binding the key the person chose for it (or its own key when none was chosen).
 * @param {Object} item - a binding; the first call keeps its own keys as `base`.
 */
function applyKeymap(item) {
  item.base ??= { codes: item.codes, shift: item.shift, byKey: item.byKey, label: item.label };
  const own = keymap[item.id];
  item.codes = own ? [own.code] : item.base.codes;
  item.shift = own?.shift ?? item.base.shift;
  item.byKey = own ? false : item.base.byKey;
  item.label = own ? labelFor(item) : item.base.label;
}

/**
 * Give the key a known shortcut has now.
 * @param {Object} item - a known shortcut.
 * @returns {string} the `event.code` the person chose for it, else its own.
 */
function codeOf(item) {
  return keymap[item.id]?.code ?? item.codes[0];
}

/**
 * Tell whether a known shortcut needs Shift now.
 * @param {Object} item - a known shortcut.
 * @returns {boolean} the Shift the person pressed for it, else its own.
 */
function shiftOf(item) {
  return keymap[item.id]?.shift ?? item.shift;
}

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
 * @param {boolean} [binding.alt=false] - require Alt (and refuse the key without it).
 * @param {Function} [binding.match] - instead of `codes`: gets the event and says whether it is this shortcut.
 * @param {string} [binding.after] - the `event.code` of the first key of a sequence (for example "KeyG"); `codes`
 *   then name the second key.
 * @param {Function} [binding.when] - says whether the shortcut is available now; when it is not, the key does nothing and the
 *   shortcut is left out of the lists (for example the shortcuts of a project on the Projects page).
 * @param {string} [binding.group] - the group of the shortcuts list (`SHORTCUT_GROUPS` of
 *   `shortcuts-dialog.js`); default: the general one.
 * @param {string} binding.label - what to show as the key, for example "1" or "?".
 * @param {Function} binding.description - returns the translated meaning (called each time it is listed).
 * @param {Function} binding.handler - what to do; gets the key event.
 * @returns {Object} the normalised binding.
 */
function makeBinding({ id = null, title = null, codes = [], shift = false, byKey = false, mod = false, alt = false, match = null, after = null, when = null, group = null, label, description, handler }) {
  const item = { id, title, codes, shift, byKey, mod, alt, match, after, when, group };
  Object.assign(item, { label, description, handler });
  if (isRemappable(item)) {
    known.set(id, { id, title, codes, shift, mod, alt, after, label, description, scope: null });
    applyKeymap(item);
  }
  return item;
}

/**
 * Make shortcuts of a page known to Settings before the page is opened (their keys, so they can be remapped and
 * checked for conflicts); the page registers the real shortcut with the same `id`, or asks `isHotkey` when it has a
 * `scope`. `codes` after the first (Numpad0 beside Digit0) work until the key is changed.
 * @param {Array<{id: string, codes: string[], shift?: boolean, mod?: boolean, alt?: boolean, after?: string|null, label: string, description: Function, title?: Function, scope?: string}>} list -
 *   the shortcuts; `title` names them in Settings when `description` needs its place ("Similarity map: Lasso").
 */
export function declareHotkeys(list) {
  for (const { id, codes, shift = false, mod = false, alt = false, after = null, label, description, title = null, scope = null } of list) {
    known.set(id, { id, title, codes, shift, mod, alt, after, label, description, scope });
  }
}

/**
 * Tell whether a key press is a declared shortcut with a `scope`, for a part of a page that answers its own keys: the
 * physical key it has now (the one chosen in Settings, else its own), Shift as it has it, Ctrl / ⌘ and Alt only when
 * it has them, and never from a text field.
 * @param {string} id - the shortcut, for example "map.lasso".
 * @param {KeyboardEvent} event - the key press (or its release, for a key held down).
 * @returns {boolean} true when the press is that shortcut; false for an id never declared.
 */
export function isHotkey(id, event) {
  const item = known.get(id);
  if (item === undefined || !isPlainPress(event, item.mod, item.alt)) {
    return false;
  }
  const codes = keymap[id] ? [keymap[id].code] : item.codes;
  return codes.includes(event.code) && shiftOf(item) === event.shiftKey;
}

/**
 * Tell whether a key press may be a key of a part of a page: not from a text field, and Ctrl / ⌘ and Alt only as asked
 * (the fixed keys there, the arrows and Space, are found by the caller).
 * @param {KeyboardEvent} event - the key press.
 * @param {boolean} [mod=false] - whether Ctrl or Command must be held.
 * @param {boolean} [alt=false] - whether Alt must be held.
 * @returns {boolean} true when the press can be a key of the page.
 */
export function isPlainPress(event, mod = false, alt = false) {
  return !isTypingTarget(event.target) && mod === (event.ctrlKey || event.metaKey) && alt === event.altKey;
}

/**
 * Give the keys a declared shortcut has now, as the lists show them.
 * @param {string} id - the shortcut.
 * @returns {string} for example "V", or "Shift + L" after the person changed it; empty for an id never declared.
 */
export function hotkeyLabel(id) {
  const item = known.get(id);
  if (item === undefined) {
    return "";
  }
  return keymap[id] === undefined ? item.label : labelFor({ ...item, codes: [codeOf(item)], shift: shiftOf(item) });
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
 * Tell whether a shortcut can be used now (it has no `when`, or its `when` says yes).
 * @param {Object} item - a binding.
 * @returns {boolean} true when the key does something now and the shortcut is listed.
 */
function isAvailable(item) {
  return item.when === null || item.when();
}

/**
 * Tell whether a shortcut of the page on screen takes the keys of a global one (so the global one does nothing here).
 * @param {Object} item - a global binding.
 * @returns {boolean} true when every key of the binding is taken by a shortcut of the page.
 */
function isShadowed(item) {
  if (item.match || item.codes.length === 0 || item.after !== null) {  // a sequence wins over the keys of the page
    return false;
  }
  return item.codes.every((code) => {
    const pressed = /** @type {KeyboardEvent} */ ({ code, key: "", shiftKey: item.shift, ctrlKey: item.mod, metaKey: false, altKey: item.alt });
    return scoped.some((mine) => matches(mine, pressed));
  });
}

/**
 * List the shortcuts that work on the page on screen: the page's own and the global ones it does not take over
 * (on the Label screen the digits label, so "1 Go to Projects" is not listed there). Keys with the same meaning
 * in the same group share one row ("Ctrl / ⌘ + Shift + Z, Ctrl / ⌘ + Y").
 * @returns {Array<{label: string, description: string, group: string|null}>} the key, its translated
 *   meaning and its group (null: the general one).
 */
export function listHotkeys() {
  const rows = [];
  for (const item of [...scoped, ...bindings.filter((binding) => !isShadowed(binding))]) {
    if (!isAvailable(item) || item.label === "") {
      continue;
    }
    const description = item.description();
    const same = rows.find((row) => row.description === description && row.group === item.group);
    if (same === undefined) {
      rows.push({ label: item.label, description, group: item.group });
    } else if (!same.label.split(", ").includes(item.label)) {
      same.label = `${same.label}, ${item.label}`;  // two keys that do the same thing share one row
    }
  }
  return rows;
}

/**
 * List the commands of the page on screen for the command palette: every binding that has an `id` (the page's own
 * and the global ones it does not take over), with its keys and what it does.
 * @returns {Array<{id: string, title: string, keys: string, run: Function}>} the translated title, the keys (empty
 *   when the command has none) and a function that runs it.
 */
export function listCommands() {
  return [...scoped, ...bindings.filter((item) => !isShadowed(item))]
    .filter((item) => item.id !== null && isAvailable(item))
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
  if (item.mod !== (event.ctrlKey || event.metaKey) || item.alt !== event.altKey) {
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
  return !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey && bindings.some((item) => item.after === event.code);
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
  if (!enabled || event.defaultPrevented) {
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
  const all = [...scoped, ...bindings].filter(isAvailable);
  // the key after g belongs to the sequence first (g o opens Overview even where O is a key of the page)
  const second = sequence ? all.find((item) => item.after !== null && matches(item, event)) : undefined;
  const match = second ?? all.find((item) => item.after === null && matches(item, event));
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
  } else if (!event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey && all.some((item) => item.after === event.code && !sequence)) {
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

/**
 * Fix the labels and keys of every binding after the keymap changed.
 */
function applyAll() {
  for (const item of [...bindings, ...scoped]) {
    if (item.base) {
      applyKeymap(item);
    }
  }
}

/**
 * List the shortcuts that can be remapped.
 * @returns {Array<{id: string, title: string, keys: string, changed: boolean, prefix: string, mod: boolean, alt: boolean}>} each with
 *   the keys it has now, the first key of its sequence ("g", empty for one key) and whether Ctrl / ⌘ or Alt goes with it.
 */
export function listRemappable() {
  return [...known.values()].map((item) => {
    const changed = keymap[item.id] !== undefined;
    const keys = hotkeyLabel(item.id);
    const prefix = item.after ? keyName(item.after).toLowerCase() : "";
    return { id: item.id, title: (item.title ?? item.description)(), keys, changed, prefix, mod: item.mod, alt: item.alt };
  });
}

/**
 * Write a key as the lists show it.
 * @param {string} id - the shortcut the key is for (its Ctrl / ⌘ and the first key of its sequence come with it).
 * @param {string} code - the `event.code`.
 * @param {boolean} shift - whether Shift is held.
 * @returns {string} for example "Shift + F2" or "g F4".
 */
export function keyLabel(id, code, shift) {
  const item = known.get(id);
  return labelFor({ codes: [code], shift, mod: item?.mod ?? false, alt: item?.alt ?? false, after: item?.after ?? null });
}

/**
 * Tell whether two known shortcuts can be pressed in the same place: one of them belongs to the whole app, or both to
 * the same part of a page.
 * @param {Object} one - a known shortcut.
 * @param {Object} other - another one.
 * @returns {boolean} true when the same key for both would clash.
 */
function sharesPlace(one, other) {
  return one.scope === null || other.scope === null || one.scope === other.scope;
}

/**
 * Find the other shortcut that already has a key (same key, Shift, Ctrl and first key of a sequence, in the same place),
 * or the fixed key of the Label screens that has it (those are checked with any first key: on the page they win over
 * the sequence; a key of a part of another page never meets them).
 * @param {string} id - the shortcut that would take the key.
 * @param {string} code - the `event.code` it would take.
 * @param {boolean|null} [shift=null] - whether it would need Shift; null: as it does now.
 * @returns {{id: string, title: string, page: boolean, ids?: string[]}|null} the shortcut or page keys in the way (`page`
 *   is true for keys of Label, `title` then names all of them), or null when the key is free.
 */
export function findConflict(id, code, shift = null) {
  const mine = known.get(id);
  const held = shift ?? shiftOf(mine);
  const other = [...known.values()].find((item) => item.id !== id && sharesPlace(item, mine) && codeOf(item) === code && shiftOf(item) === held && item.mod === mine.mod && item.alt === mine.alt && item.after === mine.after);
  if (other) {
    return { id: other.id, title: (other.title ?? other.description)(), page: false };
  }
  const fixed = mine.alt || mine.scope !== null ? null : findPageKey(code, held, mine.mod, !mine.after);  // the screens of Label use no Alt
  return fixed ? { ...fixed, page: true } : null;
}

/**
 * Give a shortcut another key, unless the key is reserved or another shortcut has it. It works at once.
 * @param {string} id - the shortcut.
 * @param {string} code - the `event.code` of the new key.
 * @param {boolean|null} [shift=null] - whether Shift is held with it; null: as the default of the shortcut.
 * @returns {{id: string, title: string, page: boolean}|null} the shortcut in the way (then nothing changed), else null.
 */
export function setKey(id, code, shift = null) {
  if (!known.has(id) || RESERVED_CODES.has(code)) {
    return null;
  }
  const conflict = findConflict(id, code, shift ?? known.get(id).shift);
  if (conflict === null) {
    keymap = { ...keymap, [id]: { code, shift } };
    writeSetting(KEYMAP_KEY, keymapText());
    applyAll();
  }
  return conflict;
}

/**
 * Give a shortcut its own key back (or every shortcut when no id is given).
 * @param {string} [id] - the shortcut; omitted: all of them.
 */
export function resetKeys(id) {
  keymap = id === undefined ? {} : Object.fromEntries(Object.entries(keymap).filter(([key]) => key !== id));
  writeSetting(KEYMAP_KEY, keymapText());
  applyAll();
}
