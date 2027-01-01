/**
 * Settings > Shortcuts: change the key of a command, see when another command has the key, and reset a changed key or all of them (Reset shows only on a changed row).
 * A person picks Change, presses the key they want (the physical key, so it works on every layout, with Shift as it
 * is pressed) and the new key works at once (`setKey` in `hotkeys.js`). Ctrl / ⌘ and the first key of a sequence
 * ("g" of "g d") stay, and the line under the list says so before the key is pressed. Esc or Tab cancels; a key another command has (also a fixed key of the Label page), or a reserved one, is
 * refused with a line under its row that names the command, and the row keeps waiting for another key. The keys are kept in the browser.
 * @module shell/keymap-settings
 */

import { el } from "./dom.js";
import { findConflict, keyLabel, listRemappable, resetKeys, setKey, RESERVED_CODES } from "./hotkeys.js";
import { t } from "./i18n.js";

/** Pressing only these keys does not choose a key. */
const MODIFIERS = /^(Shift|Control|Alt|Meta|OS)(Left|Right)?$/;

/**
 * Write the line that says what happened (a screen reader reads it).
 * @param {Object} k - the state of the list (see `showKeymap`).
 * @param {string} text - the sentence; empty clears it.
 */
function say(k, text) {
  k.status.textContent = text;
}

/**
 * Stop waiting for a key.
 * @param {Object} k - the state of the list.
 */
function disarm(k) {
  document.removeEventListener("keydown", k.onKey, true);
  k.waiting = null;
}

/**
 * Take the key pressed for the command that waits for it.
 * @param {Object} k - the state of the list.
 * @param {KeyboardEvent} event - the key press.
 */
function takeKey(k, event) {
  if (MODIFIERS.test(event.code)) {
    return;
  }
  const id = k.waiting;
  const item = k.items().find((entry) => entry.id === id);
  if (event.code === "Tab") {
    disarm(k);  // Tab keeps moving the focus
    draw(k);
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  const cancel = event.code === "Escape";
  const shift = Boolean(event.shiftKey);
  const reserved = !cancel && RESERVED_CODES.has(event.code);
  const conflict = cancel || reserved ? null : findConflict(id, event.code, shift);
  if (reserved || conflict) {
    refuse(k, id, conflict ? t(conflict.page ? "ui.keymap.conflict_page" : "ui.keymap.conflict", { key: keyLabel(id, event.code, shift), command: conflict.title }) : t("ui.keymap.reserved"));
    return;
  }
  disarm(k);
  k.notice = null;
  if (cancel) {
    say(k, "");
  } else {
    setKey(id, event.code, shift);
    const now = k.items().find((entry) => entry.id === id);
    say(k, t("ui.keymap.saved", { command: item.title, key: now.keys }));
  }
  draw(k);
  k.list.querySelector(`[data-change="${id}"]`)?.focus();
}

/**
 * Refuse a key: say why next to the row and keep waiting, so the next key is taken without clicking Change again.
 * @param {Object} k - the state of the list.
 * @param {string} id - the command that waits for a key.
 * @param {string} text - why the key cannot be used.
 */
function refuse(k, id, text) {
  k.notice = { id, text };
  say(k, text);
  draw(k);
}

/**
 * Say what to press for a command: a key, the key after the first key of its sequence, or the key that goes with
 * Ctrl / ⌘ or Alt (those parts stay).
 * @param {{prefix: string, mod: boolean, alt?: boolean}|undefined} item - the command (see `listRemappable`).
 * @returns {string} the sentence.
 */
function pressText(item) {
  if (item?.prefix) {
    return t("ui.keymap.press_after", { key: item.prefix });
  }
  if (item?.alt) {
    return t("ui.keymap.press_alt");
  }
  return t(item?.mod ? "ui.keymap.press_mod" : "ui.keymap.press");
}

/**
 * Start waiting for the key of a command.
 * @param {Object} k - the state of the list.
 * @param {string} id - the command.
 */
function arm(k, id) {
  disarm(k);
  k.notice = null;
  k.waiting = id;
  document.addEventListener("keydown", k.onKey, true);
  say(k, pressText(k.items().find((entry) => entry.id === id)));
  draw(k);
  k.list.querySelector(`[data-change="${id}"]`)?.focus();
}

/**
 * Draw one row: the command, its keys, Change and, only when the key was changed, Reset.
 * @param {Object} k - the state of the list.
 * @param {{id: string, title: string, keys: string, changed: boolean}} item - the command.
 * @returns {HTMLElement} the row.
 */
function rowFor(k, item) {
  const waiting = k.waiting === item.id;
  const notice = k.notice?.id === item.id ? el("p", { class: "field-error keymap-notice", text: k.notice.text }) : null;
  return el(
    "li",
    { class: "keymap-row" },
    el("span", { class: "keymap-name", text: item.title }),
    el("kbd", { text: waiting ? t("ui.keymap.press") : item.keys }),
    el("button", { type: "button", class: "btn btn-secondary", "data-change": item.id, "aria-pressed": String(waiting), "aria-label": t("ui.keymap.change_for", { command: item.title }), text: t("ui.keymap.change"), onclick: () => arm(k, item.id) }),
    item.changed ? el("button", { type: "button", class: "btn btn-ghost keymap-reset", "aria-label": t("ui.keymap.reset_for", { command: item.title }), text: t("ui.keymap.reset"), onclick: () => reset(k, item.id) }) : null,
    notice,
  );
}

/**
 * Give one command, or all of them, their own keys back.
 * @param {Object} k - the state of the list.
 * @param {string} [id] - the command; omitted: all.
 */
function reset(k, id) {
  disarm(k);
  k.notice = null;
  resetKeys(id);
  say(k, t(id === undefined ? "ui.keymap.reset_all_done" : "ui.keymap.reset_done"));
  draw(k);
}

/**
 * Draw the list again (also when the language changes).
 * @param {Object} k - the state of the list.
 */
function draw(k) {
  const items = k.items();
  k.list.replaceChildren(...items.map((item) => rowFor(k, item)));
  k.intro.textContent = t("ui.keymap.intro");
  k.resetAll.textContent = t("ui.keymap.reset_all");
  k.resetAll.hidden = !items.some((item) => item.changed);
  k.fixed.textContent = t("ui.keymap.fixed");
}

/**
 * Show the list of commands whose key can be changed.
 * @param {HTMLElement} host - where to draw it (in the Shortcuts card of the application Settings).
 * @param {AbortSignal} signal - aborting it (the page is left) stops the card following the language.
 */
export function showKeymap(host, signal) {
  const k = { items: listRemappable, waiting: null, notice: null, onKey: null };
  k.intro = el("p", { class: "muted" });
  k.list = el("ul", { class: "keymap" });
  k.fixed = el("p", { class: "muted" });
  k.status = el("p", { class: "muted keymap-status", role: "status" });
  k.resetAll = el("button", { type: "button", class: "btn btn-secondary", onclick: () => reset(k) });
  k.onKey = (event) => takeKey(k, event);
  host.replaceChildren(k.intro, k.list, k.status, k.fixed, el("p", {}, k.resetAll));
  draw(k);
  document.addEventListener("cl:language", () => draw(k), { signal });
}
