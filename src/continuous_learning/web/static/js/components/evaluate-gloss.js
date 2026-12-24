/**
 * The definitions under the metric cards of Evaluate, folded in one closed disclosure, the same for every type
 * (classes, multi-label, boxes, masks and regions): the numbers come first and the words are one click away.
 * @module components/evaluate-gloss
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Draw the definitions of the metrics.
 * @param {...(string|HTMLElement)} parts - the definitions, in order: the key of a text (a paragraph is made of it) or a paragraph.
 * @returns {HTMLElement} the closed `details` element.
 */
export function glossNote(...parts) {
  return el("details", { class: "eval-gloss" }, el("summary", { text: t("ui.evaluate.gloss.title") }), ...parts.map((part) => (typeof part === "string" ? el("p", { class: "muted", text: t(part) }) : part)));
}
