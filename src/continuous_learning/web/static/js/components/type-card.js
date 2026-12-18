/**
 * One card to choose an annotation type: an icon, the name of the type (the word of its badge) and the sentence
 * that says what it does. New project ticks one or more types; Change type picks one.
 * @module components/type-card
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";

/** The icon of each type, in `shell/icons.js`. */
export const TYPE_ICONS = { classification: "tag", detection: "box", segmentation: "segment", anomaly: "warning" };

/**
 * Build the card of a type.
 * @param {Object} options - the card.
 * @param {string} options.id - the type, for example "detection".
 * @param {HTMLInputElement} options.input - the checkbox or radio of the card, labelled by the title.
 * @param {string} options.titleId - the id of the title, which the input names in `aria-labelledby`.
 * @param {boolean} [options.soon] - the type arrives later: the card is dimmed and says so.
 * @returns {HTMLElement} the card (a label around the input).
 */
export function typeCard({ id, input, titleId, soon = false }) {
  input.setAttribute("aria-label", t(`ui.type.${id}.chip`));  // named by the title alone, never by its value
  return el(
    "label",
    { class: soon ? "type-card is-soon" : "type-card", "data-type": id },
    el("span", { class: "type-icon", "aria-hidden": "true" }, icon(TYPE_ICONS[id] ?? "layers")),
    el(
      "span",
      { class: "type-text" },
      el("strong", { id: titleId, text: t(`ui.type.${id}.chip`) }),
      el("span", { class: "muted", text: t(`ui.type.${id}.hint`) }),
      soon ? el("span", { class: "chip chip-warn type-soon", text: t("ui.type.soon") }) : null,
    ),
    input,
  );
}
