/**
 * The path bar of the picker: the folder shown as one button per folder of its path, as a system file dialog
 * shows it. A click on a button opens that folder. The edit button, Ctrl+L or a click on the free part of the bar
 * turns it into a text field: Enter opens the path typed, a path pasted into it opens at once, and Esc or leaving
 * the field shows the buttons again.
 * @module components/picker/picker-path
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/**
 * Cut a path into its folders, from the root, each with the path that opens it.
 * @param {string} path - an absolute path: `C:\Users\me`, `\\server\share\photos` or `/home/me` ("" for the drives).
 * @returns {Array<{name: string, path: string}>} the root first; an empty list for "".
 */
export function pathParts(path) {
  if (path === "") {
    return [];
  }
  let root = "/";
  let rest = path.split("/");
  if (path.startsWith("\\\\")) {
    const bits = path.slice(2).split("\\");
    root = `\\\\${bits[0]}\\${bits[1] ?? ""}\\`;
    rest = bits.slice(2);
  } else if (/^[a-z]:([\\/]|$)/i.test(path)) {
    root = `${path.slice(0, 2)}\\`;
    rest = path.slice(3).split(/[\\/]/);
  }
  const separator = root.endsWith("\\") ? "\\" : "/";
  const parts = [{ name: root, path: root }];
  let current = root;
  for (const name of rest.filter(Boolean)) {
    current = current.endsWith(separator) ? current + name : current + separator + name;
    parts.push({ name, path: current });
  }
  return parts;
}

/**
 * Build the path bar: the row of folders and the hidden text field.
 * @param {Object} s - the state of the picker; `s.go(path)` opens a folder.
 * @returns {HTMLElement} the bar.
 */
export function createPathBar(s) {
  s.crumbs = el("ol", { class: "path-crumbs", "aria-label": t("ui.browse.path") });
  s.typed = el("input", { class: "input path-typed", id: `${s.id}-typed`, type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", "aria-label": t("ui.browse.path"), hidden: true });
  s.typed.addEventListener("keydown", (event) => typedKey(s, event));
  s.typed.addEventListener("paste", (event) => typedPaste(s, event));
  s.typed.addEventListener("blur", () => stopTyping(s));
  const bar = el("div", { class: "path-bar" }, s.crumbs, s.typed);
  bar.addEventListener("click", (event) => {
    if (event.target === bar || event.target === s.crumbs) {
      startTyping(s);
    }
  });
  return bar;
}

/**
 * Show the folder of the listing as a row of buttons, the last one being the folder itself.
 * @param {Object} s - the state of the picker.
 */
export function showPath(s) {
  const parts = pathParts(s.data.path);
  const items = parts.length ? parts : [{ name: t("ui.browse.drives"), path: "" }];
  s.crumbs.replaceChildren(...items.map((part, index) => crumb(s, part, index === items.length - 1)));
  s.crumbs.scrollLeft = s.crumbs.scrollWidth;
}

/**
 * Make the button of one folder of the path.
 * @param {Object} s - the state of the picker.
 * @param {{name: string, path: string}} part - the folder.
 * @param {boolean} last - the folder shown.
 * @returns {HTMLLIElement} the item.
 */
function crumb(s, part, last) {
  const button = el("button", { type: "button", class: "path-crumb", "aria-current": last ? "location" : null, title: part.path || null, text: part.name, onclick: () => s.go(part.path) });
  return el("li", {}, button);
}

/**
 * Turn the bar into a text field holding the path, all of it selected.
 * @param {Object} s - the state of the picker.
 */
export function startTyping(s) {
  s.crumbs.hidden = true;
  s.typed.hidden = false;
  s.typed.value = s.data?.path ?? "";
  s.typed.focus();
  s.typed.select();
}

/**
 * Show the buttons again.
 * @param {Object} s - the state of the picker.
 */
function stopTyping(s) {
  s.typed.hidden = true;
  s.typed.removeAttribute("aria-invalid");
  s.crumbs.hidden = false;
}

/**
 * Open the path typed, and leave the field; a path that is refused stays in the field, with the reason in the
 * note, to be corrected.
 * @param {Object} s - the state of the picker; `s.go(path, true)` resolves to whether the path was shown.
 * @param {string} text - the path.
 */
async function openTyped(s, text) {
  if (text.trim() === "") {
    stopTyping(s);
    s.rows.focus();
    return;
  }
  s.typed.value = text.trim();
  if (await s.go(text.trim(), true)) {
    stopTyping(s);
    s.rows.focus();
  } else {
    s.typed.hidden = false;
    s.crumbs.hidden = true;
    s.typed.setAttribute("aria-invalid", "true");
    s.typed.focus();
    s.typed.select();
  }
}

/**
 * Enter opens the path; Esc only leaves the field (the picker stays open).
 * @param {Object} s - the state of the picker.
 * @param {KeyboardEvent} event - the key.
 */
function typedKey(s, event) {
  if (event.key !== "Enter" && event.key !== "Escape") {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  if (event.key === "Enter") {
    openTyped(s, s.typed.value);
  } else {
    stopTyping(s);
    s.rows.focus();
  }
}

/**
 * A path pasted into the empty or fully selected field opens at once.
 * @param {Object} s - the state of the picker.
 * @param {ClipboardEvent} event - the paste.
 */
function typedPaste(s, event) {
  const text = event.clipboardData?.getData("text") ?? "";
  const whole = s.typed.selectionStart === 0 && s.typed.selectionEnd === s.typed.value.length;
  if (text.trim() === "" || !whole) {
    return;
  }
  event.preventDefault();
  openTyped(s, text);
}
