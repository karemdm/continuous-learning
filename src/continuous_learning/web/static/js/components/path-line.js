/**
 * A path written whole, wherever a result says where files went (the card of an export, a toast, the Activity
 * list): the path wraps instead of being cut, and Copy path puts it on the clipboard.
 * @module components/path-line
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";

/**
 * Copy a path and say so.
 * @param {string} path - the path.
 */
function copyPath(path) {
  navigator.clipboard?.writeText(path).then(() => showToast(t("ui.export.card.copied"), { kind: "ok" }), () => undefined);
}

/**
 * Show a result with its path whole: the toast stays until it is closed (a path takes time to read) and offers Copy path
 * under the message.
 * @param {string} message - the text.
 * @param {string} path - the path of the files.
 * @param {"ok"|"warn"} [kind="ok"] - the tone of the toast.
 */
export function showPathToast(message, path, kind = "ok") {
  const toast = showToast(message, { kind, timeout: 0, actionLabel: path ? t("ui.export.card.copy") : undefined, onAction: () => copyPath(path) });
  toast.classList.add("toast-path");  // the long message takes the row beside the close button, Copy path goes under it
}

/**
 * Build a line with a path written whole and a Copy path button.
 * @param {string} path - the path.
 * @param {string} [label=""] - the word before it (for example "Folder:").
 * @returns {HTMLElement} the line.
 */
export function pathLine(path, label = "") {
  const copy = el("button", { type: "button", class: "btn btn-tertiary btn-sm", onclick: () => copyPath(path) }, icon("copy"), el("span", { text: t("ui.export.card.copy") }));
  return el("p", { class: "path-line" }, label ? el("span", { class: "muted", text: `${label} ` }) : null, el("code", { class: "path-text", text: path }), copy);
}
