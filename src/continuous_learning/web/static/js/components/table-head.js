/**
 * The head cell of a table column that has no visible title (a bar, a note): its name is for assistive technology.
 * @module components/table-head
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Make the head cell of a column with no visible title.
 * @param {string} [key="ui.table.note"] - the text key of its name.
 * @returns {HTMLElement} the `th`, with the name in a visually hidden span.
 */
export function hiddenHead(key = "ui.table.note") {
  return el("th", { scope: "col" }, el("span", { class: "sr-only", text: t(key) }));
}
